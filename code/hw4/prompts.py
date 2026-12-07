COT_PROMPT = """Розв'яжи задачу з математики для 5 класу.
Міркуй крок за кроком і уважно виконуй обчислення.
В останньому рядку напиши лише відповідь у форматі «Відповідь: <число>» без одиниць вимірювання.

Задача: {statement}"""


def cot_messages(statement):
    return [{"role": "user", "content": COT_PROMPT.format(statement=statement)}]
