import re

COT_PROMPT = """Розв'яжи задачу з математики для 5 класу.
Міркуй крок за кроком і уважно виконуй обчислення.
В останньому рядку напиши лише відповідь у форматі «Відповідь: <число>» без одиниць вимірювання.

Задача: {statement}"""

POT_PROMPT = """Розв'яжи задачу з математики для 5 класу, написавши програму на Python.
Рахуй точно: замість float використовуй цілі числа та fractions.Fraction, десяткові дроби записуй як Fraction("8.38").
Збережи відповідь у змінній answer, а в останньому рядку виведи її: print(answer).
Відповідь має бути одним числом без одиниць вимірювання.
Напиши лише код у блоці ```python```.

Задача: {statement}"""


DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")


def pot_statement(statement):
    return DECIMAL_COMMA.sub(".", statement)


def cot_messages(statement):
    return [{"role": "user", "content": COT_PROMPT.format(statement=statement)}]


def pot_messages(statement, exemplars=()):
    messages = []
    for example_statement, code in exemplars:
        messages.append({"role": "user", "content": POT_PROMPT.format(statement=pot_statement(example_statement))})
        messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
    messages.append({"role": "user", "content": POT_PROMPT.format(statement=pot_statement(statement))})
    return messages
