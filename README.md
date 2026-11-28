# ComfyUI LLM Nodes

这是一组调用外部大语言模型的 ComfyUI 自定义节点，当前支持 OpenAI 兼容的 Chat Completions 接口和 Anthropic Messages 接口。

## 节点

### LLM Prompt Assistant

统一节点。未连接 `image` 时执行提示词扩写，连接 `image` 后执行图像反推。`image` 是可选输入。`extra_prompt` 位于 `user_prompt` 下方，会追加到 `system` 消息末尾。

### LLM Fetch Model List

调用 OpenAI 兼容接口的 `/models` 端点，输出换行分隔的模型 ID 和模型数量。

提示词节点都包含独立的 `system_prompt` 和 `user_prompt` 输入。发送请求时，它们分别对应 API 请求中的 `system` 消息和 `user` 消息。

## 安装

将整个目录复制到 `ComfyUI/custom_nodes/comfyui_LLM_assistant/`，重启 ComfyUI。

ComfyUI 通常已经包含 `requests`、`numpy` 和 `Pillow`。如果当前环境缺少依赖，可以在运行 ComfyUI 的 Python 环境中安装 `requirements.txt`。

## 配置

节点中可以直接填写以下内容。

- `api_format` 选择 `OpenAI Compatible` 或 `Anthropic Messages`
- `api_url` 按所选协议填写接口地址。OpenAI 兼容模式支持 `/v1` 或 `/chat/completions`，Anthropic 模式支持 `/v1` 或 `/v1/messages`，节点会自动补全路径
- `model` 填写服务商提供的模型名称
- `api_key` 填写 API 密钥。Anthropic 模式会通过 `x-api-key` 发送，OpenAI 兼容模式会通过 `Authorization: Bearer` 发送
- `temperature` 控制输出随机性
- `max_tokens` 控制输出长度
- `seed` 作为整数发送到请求体中的 `seed` 字段
- `timeout` 控制请求超时时间，单位为秒
- `reasoning_effort` 设置通用思考强度，可选 `none`、`low`、`medium`、`high`
- `thinking_budget` 设置部分服务商支持的思考 Token 预算，设置为 `0` 时不发送该字段
- `extra_body` 填写供应商自定义 JSON 参数，会合并到请求体中，例如 `{"thinking": {"type": "enabled", "budget_tokens": 4096}}`

也可以把 API 密钥放在环境变量 `COMFYUI_LLM_API_KEY` 中，并将节点里的 `api_key` 留空。

## 兼容格式

请求格式使用常见的 OpenAI 兼容格式。

连接图片时，节点会把图片编码为 PNG data URL，并发送如下类型的用户内容。

```json
[
  {"type": "text", "text": "..."},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]
```

连接图片时要求所选模型支持视觉输入。Anthropic 模式会把图片发送为 base64 内容块。批量 IMAGE 输入当前只处理第一张图。

## 模型列表

将 `LLM Fetch Model List` 的 `api_url` 填成服务商的 Base URL 或完整接口地址，输入 API Key 后执行节点。常见写法包括：

- `https://api.example.com/v1`
- `https://api.example.com/v1/models`
- `https://api.example.com/v1/chat/completions`

节点会自动规范化为 `/models` 请求。输出的 `models` 可以连接到文本节点的字符串输入，也可以复制模型 ID 到 `model`。

思考参数由服务商和模型决定。OpenAI 兼容模式会发送 `reasoning_effort` 和 `thinking` 字段。Anthropic 模式会把思考强度映射为 `thinking.budget_tokens`。服务商使用其他字段时，使用 `extra_body` 覆盖或补充请求参数。Anthropic 模式不会发送 `seed` 字段。

## 导出安全处理

前端扩展会在工作流序列化导出时，只对 `LLM Prompt Assistant` 和 `LLM Fetch Model List` 节点的 `api_key` 字段清空。当前节点中的 API Key 不会被修改，`system_prompt`、`user_prompt`、`extra_prompt` 和其他参数也不会被清理。
