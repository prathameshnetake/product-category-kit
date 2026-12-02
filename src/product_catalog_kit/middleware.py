import logging
import sys

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(handler)


class Trace(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        logger.info("model messages=%s", len(request.messages))
        return handler(request)

    async def awrap_model_call(self, request, handler):
        logger.info("model messages=%s", len(request.messages))
        return await handler(request)

    def wrap_tool_call(self, request, handler):
        logger.info("tool %s", request.tool_call.get("name"))
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        logger.info("tool %s", request.tool_call.get("name"))
        return await handler(request)


trace = Trace()
