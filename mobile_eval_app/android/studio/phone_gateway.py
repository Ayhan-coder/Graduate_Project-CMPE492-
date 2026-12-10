"""Pair an EduTerm Android build with the local desktop server over Wi-Fi."""

import argparse
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from urllib.parse import parse_qs

import httpx
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse, RedirectResponse, StreamingResponse
from starlette.routing import Route

PAIR_PATH = "/__eduterm_pair"
COOKIE = "eduterm_phone"
UPSTREAM = httpx.URL("http://127.0.0.1:7860")
HOP_HEADERS = {b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
               b"te", b"trailer", b"transfer-encoding", b"upgrade"}


def lan_address(value):
    address = IPv4Address(value)
    networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if not any(address in IPv4Network(network) for network in networks):
        raise argparse.ArgumentTypeError("Enter the computer's private Wi-Fi IPv4 address.")
    return address


def prepare(directory, address):
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "EduTerm Phone Pairing")])
    server_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, str(address))])
    base = (x509.CertificateBuilder().issuer_name(ca_name).not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=365)))
    ca_identifier = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())
    ca_cert = (base.subject_name(ca_name).public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
               .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, None, None), critical=True)
               .add_extension(ca_identifier, critical=False)
               .sign(ca_key, hashes.SHA256()))
    server_cert = (base.subject_name(server_name).public_key(server_key.public_key())
                   .serial_number(x509.random_serial_number())
                   .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                   .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_identifier),
                                  critical=False)
                   .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                   .add_extension(x509.SubjectAlternativeName([x509.IPAddress(address)]), critical=False)
                   .sign(ca_key, hashes.SHA256()))
    (directory / "ca.pem").write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    (directory / "server.pem").write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    (directory / "server.key").write_bytes(server_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    (directory / "pair-code.txt").write_text(token_urlsafe(12) + "\n", encoding="ascii")


def forward_headers(headers, excluded):
    connection_headers = {part.strip().lower() for name, value in headers if name.lower() == b"connection"
                          for part in value.split(b",")}
    return [(name, value) for name, value in headers
            if name.lower() not in HOP_HEADERS | excluded | connection_headers]


def create_app(pair_code):
    session = token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5), trust_env=False) as client:
            app.state.upstream = client
            yield

    async def pair(request: Request):
        if request.headers.get("content-type", "").split(";", 1)[0] != "application/x-www-form-urlencoded":
            return PlainTextResponse("Pairing code required", status_code=400)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 512:
                return PlainTextResponse("Pairing request too large", status_code=413)
            body.extend(chunk)
        values = parse_qs(body.decode("utf-8", errors="replace"))
        code = values.get("code", [""])[0].encode("utf-8")
        if not compare_digest(code, pair_code):
            return PlainTextResponse("Invalid pairing code", status_code=401)
        response = RedirectResponse("/", status_code=303, headers={"Cache-Control": "no-store"})
        response.set_cookie(COOKIE, session, httponly=True, secure=True, samesite="strict", max_age=86400)
        return response

    async def proxy(request: Request):
        cookie = request.cookies.get(COOKIE, "").encode("utf-8")
        if not compare_digest(cookie, session.encode("ascii")):
            return PlainTextResponse("EduTerm phone pairing required", status_code=401,
                                     headers={"Cache-Control": "no-store"})
        path = request.scope["raw_path"]
        if request.scope["query_string"]:
            path += b"?" + request.scope["query_string"]
        headers = forward_headers(request.headers.raw, {b"host", b"cookie"})
        body = request.stream() if "content-length" in request.headers or "transfer-encoding" in request.headers else None
        upstream = request.app.state.upstream
        try:
            response = await upstream.send(upstream.build_request(
                request.method, UPSTREAM.copy_with(raw_path=path), headers=headers, content=body), stream=True)
        except httpx.RequestError:
            return PlainTextResponse("The desktop EduTerm server is unavailable", status_code=502)

        async def stream():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()

        result = StreamingResponse(stream(), status_code=response.status_code)
        result.raw_headers = forward_headers(response.headers.raw, {b"set-cookie"})
        return result

    return Starlette(lifespan=lifespan, routes=[
        Route(PAIR_PATH, pair, methods=["POST"]),
        Route("/{path:path}", proxy, methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "serve"))
    parser.add_argument("--host", required=True, type=lan_address)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--port", default=17861, type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        if (args.directory / "ca.pem").exists():
            parser.error("Choose a fresh directory when preparing a new pairing.")
        prepare(args.directory, args.host)
        return
    app = create_app((args.directory / "pair-code.txt").read_bytes().strip())
    uvicorn.run(app, host=str(args.host), port=args.port, access_log=False,
                ssl_certfile=str(args.directory / "server.pem"), ssl_keyfile=str(args.directory / "server.key"))


if __name__ == "__main__":
    main()
