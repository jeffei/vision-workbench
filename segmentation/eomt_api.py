"""HTTP routes for the isolated EoMT image segmentation worker."""

import json
import logging
from pathlib import Path
import subprocess
import tempfile
from typing import Annotated, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from . import ROOT
from .eomt_catalog import PYTHON, TASKS, missing_files


def create_router(lock, read_image):
    """Builds EoMT availability and inference routes using the shared lock."""
    router = APIRouter(prefix="/api/eomt")

    @router.get("/status")
    def status():
        return {
            task: {"model": spec[0], "missing": missing_files(task)}
            for task, spec in TASKS.items()
        }

    @router.post("")
    def segment(
        file: UploadFile = File(...),
        task: str = Form(...),
        score_threshold: Annotated[Optional[float], Form(ge=0, le=1)] = None,
        overlap_threshold: Annotated[Optional[float], Form(ge=0, le=1)] = None,
    ):
        if task not in TASKS:
            raise HTTPException(400, "未知的 EoMT 分割任务")
        if (task == "semantic" and score_threshold is not None) or (
            task != "panoptic" and overlap_threshold is not None
        ):
            raise HTTPException(400, "当前 EoMT 任务不支持该阈值")
        settings = {}
        if task != "semantic":
            default = 0.8 if task == "panoptic" else 0.5
            settings["score_threshold"] = (
                default if score_threshold is None else score_threshold
            )
        if task == "panoptic":
            settings["overlap_threshold"] = (
                0.8 if overlap_threshold is None else overlap_threshold
            )
        image = read_image(file)
        missing = missing_files(task)
        if missing:
            raise HTTPException(503, "尚需安装：" + "、".join(missing))
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "本机正在推理，请稍后重试")
        try:
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "image.png"
                result = Path(folder) / "result.json"
                image.save(source)
                subprocess.run(
                    [
                        str(PYTHON),
                        "-m",
                        "segmentation.eomt_infer",
                        task,
                        str(source),
                        str(result),
                        json.dumps(settings),
                    ],
                    cwd=ROOT,
                    check=True,
                    timeout=600,
                )
                return {**json.loads(result.read_text()), **settings}
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "本机 EoMT 推理超时")
        except (subprocess.CalledProcessError, OSError, ValueError):
            logging.exception("EoMT inference failed")
            raise HTTPException(500, "EoMT 运行失败，请查看本地服务日志")
        finally:
            lock.release()

    return router
