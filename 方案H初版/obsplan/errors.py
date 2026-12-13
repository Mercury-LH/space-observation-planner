"""面向用户的错误：消息本身就是给用户看的中文提示，任务状态里原样显示（不加异常类名前缀）。"""


class UserError(Exception):
    pass
