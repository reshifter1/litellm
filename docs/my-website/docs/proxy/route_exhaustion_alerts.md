# Route exhaustion alerts

`litellm.proxy.hooks.route_exhaustion_alerts.RouteExhaustionAlertCallback` builds a safe event after all deployments of a target model group fail and sends it through a replaceable transport. The default target groups are `base` and `smart`. Alias requests match when the selected deployment resolves to one of the target groups.

## Event format

The transport receives the safe event before Telegram formatting:

```json
{
  "event": "litellm_route_exhausted",
  "model_group": "base",
  "requested_model": "base-alias",
  "status_code": 502,
  "error_type": "BadGatewayError",
  "attempts": [
    {
      "attempt": 1,
      "deployment_id": "dep-base-order1",
      "order": 1,
      "status_code": 503,
      "error_type": "ServiceUnavailableError"
    },
    {
      "attempt": 2,
      "deployment_id": "dep-base-order2",
      "order": 2,
      "status_code": 502,
      "error_type": "BadGatewayError"
    }
  ]
}
```

`requested_model` is present when the public request name differs from the resolved target group. Attempt entries come from real deployment hook calls. `status_code` on an attempt is the last known provider status for that attempt, and `status_code` at the top level is the final provider error status. The callback does not copy prompts, messages, credentials, headers, raw exception text, tracebacks, or URLs into the event or Telegram text.

## Telegram transport

`TelegramBotTransport` formats the event with `format_telegram_message` into plain text and posts only `chat_id` and `text` to the Telegram API. The module-level `proxy_handler_instance` uses `DisabledTransport`, so importing or registering it does not send anything. To enable sending, provide the transport in a separate module:

```python
from litellm.proxy.hooks.route_exhaustion_alerts import (
    RouteExhaustionAlertCallback,
    TelegramBotTransport,
)

proxy_handler_instance = RouteExhaustionAlertCallback(
    transport=TelegramBotTransport(
        bot_token="<bot token from the deployment secret store>",
        chat_id="<chat id>",
    ),
)
```

Do not put the token or chat id in committed configuration. The callback does not read new environment variables; the deployment integration should pass credentials from its existing secret mechanism.

Example proxy configuration:

```yaml
model_list:
  - model_name: base
    litellm_params:
      model: openai/shared-model
      api_base: https://provider.example/v1
      api_key: secret-from-deployment-store
      order: 1
      num_retries: 0
    model_info:
      id: dep-base-order1
  - model_name: base
    litellm_params:
      model: openai/shared-model
      api_base: https://provider.example/v1
      api_key: secret-from-deployment-store
      order: 2
      num_retries: 0
    model_info:
      id: dep-base-order2
  - model_name: smart
    litellm_params:
      model: openai/shared-model
      api_base: https://provider.example/v1
      api_key: secret-from-deployment-store
      order: 1
      num_retries: 0
    model_info:
      id: dep-smart-order1
  - model_name: smart
    litellm_params:
      model: openai/shared-model
      api_base: https://provider.example/v1
      api_key: secret-from-deployment-store
      order: 2
      num_retries: 0
    model_info:
      id: dep-smart-order2

router_settings:
  model_group_alias:
    base-alias: base
    smart-alias: smart

litellm_settings:
  callbacks:
    - route_alerts_enabled.proxy_handler_instance
```

If the callback module is loaded directly from the package, use `litellm.proxy.hooks.route_exhaustion_alerts.proxy_handler_instance`; it uses the disabled transport until a module with an injected transport is referenced. Do not register the built-in Slack/webhook alerting for the same event, or the sink receives a second, unsafe event.

## Connecting the QA mock sink

For the local QA verifier, put a small wrapper module in the mounted `/work` directory and pass it through `--callbacks`. The mock transport posts the safe event JSON to the loopback mock sink:

```python
# /work/route_alerts_mock.py
from litellm.proxy.hooks.route_exhaustion_alerts import (
    JsonWebhookTransport,
    RouteExhaustionAlertCallback,
)

proxy_handler_instance = RouteExhaustionAlertCallback(
    transport=JsonWebhookTransport("http://127.0.0.1:<MOCK_PORT>/sink"),
)
```

Run with `--callbacks route_alerts_mock.proxy_handler_instance`. In the candidate config template, remove `general_settings.alerting`, `general_settings.alert_types`, and `general_settings.alert_to_webhook_url` so the built-in Slack-compatible alerting does not post its own events to the same `/sink`. The mock must bind to loopback only; no real Telegram, provider, or external request is made.

## Partial streaming responses

A stream that already delivered a non-empty content, reasoning, or tool/function call chunk and then fails is a partial response. The client receives the streaming error from the core streaming path, but this callback does not send a Telegram alert for that partial output. It also returns `None` from the failure hook in that case. The callback clears the request state and only alerts when actual deployment attempts ended without delivering output.

## Per-attempt outcome integration

`async_pre_call_deployment_hook` records each deployment attempt with its `deployment_id` and `order`. The router/streaming core calls `async_route_attempt_failed` after each failed deployment attempt (HTTP/provider failures and streaming failures before any output is delivered) with the actual deployment id, order, status and error type:

```python
await callback.async_route_attempt_failed(
    request_id=litellm_call_id,
    deployment_id=(deployment.get("model_info") or {}).get("id"),
    order=litellm.utils._get_deployment_order(deployment),
    status_code=provider_status_code,
    error_type=exception_type_name,
    model_group=deployment.get("model_name"),
)
```

The call is made for every active callback exposing this method and is idempotent per pending attempt; it never changes the client error. `async_log_failure_event` remains a best-effort fallback that only fills an existing unfinished attempt matched by deployment id and never appends a misattributed attempt. Successful attempts are not recorded; success cleanup happens through `async_post_call_success_hook`, `async_log_success_event`, or the streaming iterator's normal completion. State is keyed by `litellm_call_id`, so parallel requests stay isolated, and stale states are removed after the TTL (default 1800 seconds).

## Client error transformation

On a final failure for a target group with at least one attempt and no partial output, the failure hook returns an `HTTPException` with the same numeric status code as the last provider error. Its detail contains only `error`, `model_group`, `attempts`, and optionally `error_type`; it does not include raw exception text or the original provider message. If the last exception has no numeric status code, the callback leaves the client response unchanged and still sends the single safe event. Successful fallback attempts and requests for other groups are not alerted.
