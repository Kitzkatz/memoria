import threading
import time

from core.logger import debug, warn
import requests
from cache.config import settings

#: how long an unreachable server is left alone before it is tried again
RETRY_AFTER_SECONDS = 30.0
#: waiting for a connection; LLM_TIMEOUT still applies to the answer
CONNECT_TIMEOUT_SECONDS = 10.0

_lock = threading.Lock()
_warned = False
_down_until: dict = {}


def _warn_once(url: str, reason: str) -> None:
    """One warning per process for any LLM failure; later ones only show with debug logging."""
    global _warned
    with _lock:
        first, _warned = not _warned, True
    if first:
        warn(f"LLM request to {url} failed: {reason}. Continuing without it; further LLM errors are not shown.")
    else:
        debug(f"LLM request to {url} failed: {reason}", category="llm")


def reset_failure_state() -> None:
    """Forget earlier failures (used by tests)."""
    global _warned
    with _lock:
        _warned = False
        _down_until.clear()


def _timeouts():
    return (min(CONNECT_TIMEOUT_SECONDS, settings.LLM_TIMEOUT), settings.LLM_TIMEOUT)


class LLMAdapter:

    def chat(self, prompt: str):
        """
        Send a prompt to the LLM and return the response text.

        Args:
            prompt: The prompt to send

        Returns:
            str: The LLM response text

        Raises:
            requests.exceptions.RequestException: If the request fails
            KeyError: If the response is malformed
        """
        url = f"{settings.LLM_URL}{settings.LLM_ENDPOINT}"
        if time.monotonic() < _down_until.get(url, 0.0):
            return ""                                # known to be unreachable: don't try, don't log
        debug(f"LLM request to {url}", category="llm")

        payload = {
            "prompt": prompt,
            "max_tokens": settings.LLM_MAX_TOKENS,
            "temperature": settings.LLM_TEMPERATURE,
            "repeat_penalty": 1.1
        }

        # Add stop tokens if configured
        if hasattr(settings, "LLM_STOP_TOKENS") and settings.LLM_STOP_TOKENS:
            payload["stop"] = settings.LLM_STOP_TOKENS

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=_timeouts()
            )
            response.raise_for_status()

            # Only log response details if debug is enabled
            debug(f"LLM response status: {response.status_code}", category="llm")
            debug(f"LLM raw response: {response.text[:200]}...", category="llm")

            data = response.json()

            # Handle different response formats
            if "choices" in data and len(data["choices"]) > 0:
                # OpenAI-style response
                choice = data["choices"][0]
                if "text" in choice:
                    text = choice["text"]
                elif "message" in choice and "content" in choice["message"]:
                    text = choice["message"]["content"]
                else:
                    _warn_once(url, "unexpected response format")
                    return ""
            elif "response" in data:
                # Simpler API format
                text = data["response"]
            else:
                _warn_once(url, "unknown response format")
                return ""

            if not text or not text.strip():
                _warn_once(url, "empty response")
                return ""

            debug(f"LLM response: {text[:100]}...", category="llm")
            return text.strip()

        except requests.exceptions.ConnectionError:          # includes connect timeouts
            _down_until[url] = time.monotonic() + RETRY_AFTER_SECONDS
            _warn_once(url, "server not reachable")
            return ""
        except requests.exceptions.Timeout:
            _warn_once(url, f"no answer within {settings.LLM_TIMEOUT}s")
            return ""
        except requests.exceptions.HTTPError as e:
            status = getattr(e.response, "status_code", "error")
            _warn_once(url, f"server answered HTTP {status}")
            return ""
        except Exception as e:
            _warn_once(url, type(e).__name__)
            return ""

    def chat_with_history(self, prompt: str, history: list = None):
        """
        Send a prompt with conversation history.

        Args:
            prompt: The prompt to send
            history: List of previous messages (optional)

        Returns:
            str: The LLM response text
        """
        if history is None:
            history = []

        # Build conversation context
        context = ""
        for msg in history:
            context += f"{msg.get('role', 'user')}: {msg.get('content', '')}\n"

        context += f"user: {prompt}\nassistant:"

        return self.chat(context)

    def stream_chat(self, prompt: str):
        """
        Stream response from the LLM (if supported).

        Returns:
            generator: Yields chunks of the response
        """
        url = f"{settings.LLM_URL}{settings.LLM_ENDPOINT}"
        payload = {
            "prompt": prompt,
            "max_tokens": settings.LLM_MAX_TOKENS,
            "temperature": settings.LLM_TEMPERATURE,
            "stream": True
        }

        try:
            response = requests.post(
                url,
                json=payload,
                stream=True,
                timeout=_timeouts()
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    decoded = line.decode('utf-8')
                    if decoded.startswith('data: '):
                        yield decoded[6:]

        except Exception as e:
            _warn_once(url, type(e).__name__)
            yield "[ERROR: the LLM request failed]"
