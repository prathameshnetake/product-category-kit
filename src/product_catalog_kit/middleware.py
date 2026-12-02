import logging

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger(__name__)


class LogModelCall(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        logger.info("model call messages=%s", len(request.messages))
        return handler(request)

    async def awrap_model_call(self, request, handler):
        logger.info("model call messages=%s", len(request.messages))
        return await handler(request)


log_model_call = LogModelCall()
