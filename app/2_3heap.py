class TwoThreeHeap:

    def __init__(self):
        self.heap = []

    def pop(self):
        if len(self.heap) == 0:
        return "Куча пуста"
    def remove(self):

        if len(self.heap) == 0:
            return "Ошибка! Куча пуста."
