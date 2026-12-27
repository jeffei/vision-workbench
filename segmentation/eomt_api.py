import json
import logging
import subprocess
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from . import ROOT
from .eomt_catalog import PYTHON, TASKS, missing_files


def create_router(lock, read_image):
    router = APIRouter(prefix='/api/eomt')

    @router.get('/status')
    def status():
        return {task: {'model': spec[0], 'missing': missing_files(task)} for task, spec in TASKS.items()}

    @router.post('')
    def segment(file: UploadFile = File(...), task: str = Form(...)):
        if task not in TASKS:
            raise HTTPException(400, '未知的 EoMT 分割任务')
        image = read_image(file)
        missing = missing_files(task)
        if missing:
            raise HTTPException(503, '尚需安装：' + '、'.join(missing))
        if not lock.acquire(blocking=False):
            raise HTTPException(409, '本机正在推理，请稍后重试')
        try:
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / 'image.png'
                result = Path(folder) / 'result.json'
                image.save(source)
                subprocess.run([str(PYTHON), '-m', 'segmentation.eomt_infer', task, str(source), str(result)],
                               cwd=ROOT, check=True, timeout=600)
                return json.loads(result.read_text())
        except subprocess.TimeoutExpired:
            raise HTTPException(504, '本机 EoMT 推理超时')
        except (subprocess.CalledProcessError, OSError, ValueError):
            logging.exception('EoMT inference failed')
            raise HTTPException(500, 'EoMT 运行失败，请查看本地服务日志')
        finally:
            lock.release()

    return router
