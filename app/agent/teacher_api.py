from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any, Dict, Optional

from app.agent.dialog_llm_v3 import DialogLLMAgentV3


app = FastAPI(title="Teacher Agent API", version="1.0")


class TeacherRequest(BaseModel):
    instruction: str
    context: Dict[str, Any] = {}


class TeacherResponse(BaseModel):
    ok: bool
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


dm = DialogLLMAgentV3()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/teacher/infer", response_model=TeacherResponse)
async def teacher_infer(req: TeacherRequest):
    try:
        result = dm.handle(req.instruction, ctx=req.context or {})
        return TeacherResponse(ok=True, output=result)
    except Exception as e:
        return TeacherResponse(ok=False, error=str(e))