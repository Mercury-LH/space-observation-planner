# 算法插件目录

- `algorithms/`：放进来的 `.py` 文件会被平台自动加载，出现在界面的"规划算法"列表和 `GET /api/algorithms` 里。
  下划线开头的文件（如 `_template.py`）不加载。
- `examples/`：示例算法，默认**不加载**。用环境变量 `OBSPLAN_EXAMPLES=1` 启动 API 和 worker 时才出现；
  或者把文件复制到 `algorithms/`。
- 额外的插件目录：环境变量 `OBSPLAN_PLUGIN_DIR=/path/a:/path/b`。

接入步骤和接口约定见 `../docs/算法接入模板.md`。插件是会被服务进程执行的 Python 代码，只放自己信任的文件。
