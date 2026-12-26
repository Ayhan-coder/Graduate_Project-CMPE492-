const { app, BrowserWindow, Menu, dialog, shell, session } = require('electron');
const { spawn, execSync } = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const net = require('node:net');
const path = require('node:path');

const HOST = '127.0.0.1';
const DEFAULT_PORT = 7860;

let mainWindow = null;
let splashWindow = null;
let backendProc = null;
let backendOwned = false;
let activeUrl = null;
let backendLogs = [];

function appendLog(chunk) {
  const text = chunk.toString('utf8');
  backendLogs.push(text);
  if (backendLogs.length > 120) backendLogs.shift();
}

function findBundledRoot() {
  // When installed via EduTerm-AI-Setup.exe, bundled runtime lives in <app>/resources/
  const candidates = [
    process.resourcesPath,
    path.join(path.dirname(process.execPath), 'resources'),
  ].filter(Boolean);

  for (const resDir of candidates) {
    const pyExe = path.join(resDir, 'python', 'python.exe');
    const runGui = path.join(resDir, 'backend', 'experiments', 'run_gui.py');
    if (fs.existsSync(pyExe) && fs.existsSync(runGui)) {
      return {
        resDir,
        pyExe,
        expDir: path.join(resDir, 'backend', 'experiments'),
        binDir: path.join(resDir, 'bin'),
      };
    }
  }
  return null;
}

function findExperimentsDir() {
  const bundled = findBundledRoot();
  if (bundled) return bundled.expDir;

  // Fallback for dev mode: search upward from executable dir, app path, and cwd
  const roots = [
    process.env.EDUTERM_ROOT,
    path.dirname(process.execPath),
    app.getAppPath(),
    __dirname,
    process.cwd(),
  ].filter(Boolean);

  for (const base of roots) {
    let cur = path.resolve(base);
    for (let depth = 0; depth < 6; depth++) {
      const candidate = path.join(cur, 'experiments', 'run_gui.py');
      if (fs.existsSync(candidate)) {
        return path.join(cur, 'experiments');
      }
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }
  return null;
}

function checkHealth(port) {
  return new Promise((resolve) => {
    const req = http.get(
      { host: HOST, port, path: '/api/health', timeout: 1000 },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      }
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

function findFreePort(startPort) {
  return new Promise((resolve, reject) => {
    const tryPort = (p) => {
      if (p > startPort + 50) return reject(new Error('No free port available'));
      const srv = net.createServer();
      srv.once('error', () => tryPort(p + 1));
      srv.once('listening', () => {
        srv.close(() => resolve(p));
      });
      srv.listen(p, HOST);
    };
    tryPort(startPort);
  });
}

function stopBackend() {
  if (backendOwned && backendProc && backendProc.pid) {
    const pid = backendProc.pid;
    backendProc = null;
    backendOwned = false;
    try {
      if (process.platform === 'win32') {
        execSync(`taskkill /PID ${pid} /T /F`, { stdio: 'ignore' });
      } else {
        process.kill(-pid, 'SIGTERM');
      }
    } catch {
      // already exited
    }
  }
}

async function ensureBackend(updateStatus) {
  // 1. Reuse already-running healthy EduTerm AI backend if present
  if (await checkHealth(DEFAULT_PORT)) {
    updateStatus('Connected to running EduTerm AI Studio...');
    backendOwned = false;
    return `http://${HOST}:${DEFAULT_PORT}`;
  }

  const bundled = findBundledRoot();
  const expDir = bundled ? bundled.expDir : findExperimentsDir();
  if (!expDir) {
    throw new Error(
      'Could not locate experiments/run_gui.py.\nPlease reinstall EduTerm AI using EduTerm-AI-Setup.exe.'
    );
  }

  const port = await findFreePort(DEFAULT_PORT);
  updateStatus(`Launching EduTerm AI engine on port ${port}...`);

  const pyCmd = process.env.EDUTERM_PYTHON || (bundled ? bundled.pyExe : 'python');
  const childEnv = {
    ...process.env,
    PYTHONUTF8: '1',
    PYTHONUNBUFFERED: '1',
    EDUTERM_CONSUMER_MODE: process.env.EDUTERM_CONSUMER_MODE || '1',
  };
  if (bundled) {
    const extraPaths = [bundled.binDir, path.dirname(bundled.pyExe)].filter((d) => fs.existsSync(d));
    if (extraPaths.length) {
      childEnv.PATH = extraPaths.join(path.delimiter) + path.delimiter + (childEnv.PATH || '');
    }
    const userCache = path.join(app.getPath('userData'), 'hf_cache');
    fs.mkdirSync(userCache, { recursive: true });
    childEnv.HF_HOME = childEnv.HF_HOME || userCache;
    childEnv.EDUTERM_BUNDLED = '1';
  }

  backendLogs = [];
  backendProc = spawn(
    pyCmd,
    ['run_gui.py', '--no-browser', '--host', HOST, '--port', String(port)],
    {
      cwd: expDir,
      windowsHide: true,
      env: childEnv,
    }
  );
  backendOwned = true;
  backendProc.stdout.on('data', appendLog);
  backendProc.stderr.on('data', appendLog);

  let exitedEarly = false;
  let exitCode = null;
  backendProc.once('exit', (code) => {
    exitedEarly = true;
    exitCode = code;
  });

  // Poll /api/health up to 45s (covers first-time FastAPI/torch import)
  const deadline = Date.now() + 45000;
  while (Date.now() < deadline) {
    if (exitedEarly) {
      throw new Error(
        `Backend exited early (code ${exitCode}).\n\nLast logs:\n${backendLogs.slice(-12).join('')}`
      );
    }
    if (await checkHealth(port)) {
      return `http://${HOST}:${port}`;
    }
    await new Promise((r) => setTimeout(r, 350));
  }

  throw new Error(
    `Timed out waiting for EduTerm AI backend on port ${port}.\n\nLast logs:\n${backendLogs.slice(-12).join('')}`
  );
}

function createSplash() {
  splashWindow = new BrowserWindow({
    width: 480,
    height: 290,
    frame: false,
    transparent: false,
    resizable: false,
    center: true,
    backgroundColor: '#0b1120',
    icon: path.join(__dirname, 'assets', 'icon.ico'),
    webPreferences: { nodeIntegration: false, contextIsolation: true },
  });
  splashWindow.loadFile(path.join(__dirname, 'splash.html'));
}

function setSplashStatus(msg) {
  if (splashWindow && !splashWindow.isDestroyed()) {
    splashWindow.webContents
      .executeJavaScript(`document.getElementById('status').textContent = ${JSON.stringify(msg)};`)
      .catch(() => {});
  }
}

function buildMenu() {
  Menu.setApplicationMenu(null);
}

function createMainWindow(url) {
  activeUrl = url;
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1024,
    minHeight: 680,
    title: 'EduTerm AI — Bilingual Lecture Studio',
    backgroundColor: '#0b1120',
    autoHideMenuBar: true,
    show: false,
    icon: path.join(__dirname, 'assets', 'icon.ico'),
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
    },
  });
  mainWindow.setMenuBarVisibility(false);

  // Grant camera/mic permissions for local studio eye-tracking and voice features
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(['media', 'clipboard-read', 'clipboard-sanitized-write'].includes(permission));
  });

  mainWindow.webContents.setWindowOpenHandler(({ url: target }) => {
    if (target.startsWith('http://127.0.0.1') || target.startsWith('http://localhost')) {
      return { action: 'allow' };
    }
    shell.openExternal(target);
    return { action: 'deny' };
  });

  mainWindow.once('ready-to-show', () => {
    if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.close();
      splashWindow = null;
    }
    mainWindow.show();
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  mainWindow.loadURL(url);
}

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.whenReady().then(async () => {
    buildMenu();
    createSplash();
    try {
      const url = await ensureBackend(setSplashStatus);
      setSplashStatus('Opening EduTerm AI Studio...');
      createMainWindow(url);
    } catch (err) {
      if (splashWindow && !splashWindow.isDestroyed()) splashWindow.close();
      dialog.showErrorBox('EduTerm AI Startup Error', err.message || String(err));
      app.quit();
    }
  });

  app.on('before-quit', stopBackend);
  app.on('window-all-closed', () => {
    stopBackend();
    app.quit();
  });
}
