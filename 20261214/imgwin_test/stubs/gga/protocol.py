class Action:
    def __init__(self, tool, params, meta=None):
        self.tool, self.params, self.meta = tool, params, meta or {}
