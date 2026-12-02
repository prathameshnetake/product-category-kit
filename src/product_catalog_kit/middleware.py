from collections.abc import Callable

from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call


@wrap_model_call
def keep_recent_messages(request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]):
    if len(request.messages) > 8:
        request = request.override(messages=request.messages[-8:])
    return handler(request)
