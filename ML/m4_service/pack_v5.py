"""Package the exported Linux image and a Windows launcher."""
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "bundle"
START = r"""@echo off
setlocal
pushd "%~dp0" || exit /b 1
docker info >nul 2>&1 || goto error
docker container inspect salary-navigator-v5.1 >nul 2>&1
if not errorlevel 1 goto existing
docker load -i salary-navigator-v5.1.tar || goto error
docker run -d --name salary-navigator-v5.1 -p 127.0.0.1:8089:8000 salary-navigator:5.1 || goto error
goto ready
:existing
docker start salary-navigator-v5.1 || goto error
:ready
echo Waiting for http://127.0.0.1:8089/
for /l %%i in (1,1,60) do (
    docker inspect -f "{{.State.Health.Status}}" salary-navigator-v5.1 | findstr /x healthy >nul && goto open
    timeout /t 2 /nobreak >nul
)
:error
echo Check Docker Desktop, Linux containers, port 8089 and docker logs salary-navigator-v5.1.
pause
popd
exit /b 1
:open
start "" "http://127.0.0.1:8089/"
popd
exit /b 0
"""


def main():
    image = BUNDLE / "salary-navigator-v5.1.tar"
    target = image.with_suffix(".zip")
    guide = (ROOT / "README.md").read_text(encoding="utf-8-sig").split("## API")[0]
    guide = "## Запуск из готового комплекта Windows" + guide.split("## Запуск из готового комплекта Windows", 1)[1]
    with ZipFile(target, "w") as archive:
        archive.write(image, image.name)
        archive.writestr("start.cmd", START.replace("\n", "\r\n").encode("ascii"))
        archive.writestr("README.txt", guide.replace("\n", "\r\n").encode("utf-8-sig"))
    with ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(bad)
        print(archive.namelist(), target.stat().st_size)


if __name__ == "__main__":
    main()
