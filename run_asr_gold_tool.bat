@echo off
chcp 65001 >nul
echo =====================================================================
echo   EduTerm AI - ASR Gold Transkript Studyosu
echo =====================================================================
echo.
echo ASR Gold arayuzu baslatiliyor ve tarayiciniz aciliyor...
python "%~dp0experiments\gui\asr_gold_annotator.py"
pause
