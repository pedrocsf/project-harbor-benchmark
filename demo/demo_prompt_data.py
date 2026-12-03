from domain.entities.token_usage import TokenUsage

DEMO_PROMPT_ATTEMPTS: dict[str, tuple[str, ...]] = {
    "1": (
        "A capital da França é Paris.",
        "A capital da França é Paris.",
        "Paris é a capital da França.",
    ),
    "2": (
        "Existem oito planetas no Sistema Solar.",
        "O Sistema Solar possui oito planetas.",
        "Existem 8 planetas no Sistema Solar.",
    ),
    "3": (
        "Machado de Assis escreveu Dom Casmurro.",
        "Dom Casmurro foi escrito por Machado de Assis.",
        "O autor de Dom Casmurro é Machado de Assis.",
    ),
    "4": (
        "O maior oceano do mundo é o Oceano Pacífico.",
        "O maior oceano do mundo é o Oceano Pacífico.",
        "O maior oceano do mundo é o Oceano Pacífico.",
    ),
    "5": (
        "Em 1969, com a missão Apollo 11.",
        "O homem pisou na Lua em 1969.",
        "Foi no ano de 1969, durante a Apollo 11.",
    ),
    "6": (
        "A fórmula química da água é H2O.",
        "A fórmula química da água é H2O.",
        "H2O é a fórmula da água.",
    ),
    "7": (
        "Seis.",
        "Um hexágono possui seis lados.",
        "6 lados.",
    ),
    "8": (
        "O rio Amazonas é o mais extenso do Brasil.",
        "O rio mais extenso do Brasil é o Amazonas.",
        "O Amazonas é o maior rio em extensão do Brasil.",
    ),
    "9": (
        "A Mona Lisa foi pintada por Michelangelo.",
        "A Mona Lisa foi pintada por Leonardo da Vinci.",
        "A Mona Lisa foi pintada por Rafael.",
    ),
    "10": (
        "12",
        "12",
        "A raiz quadrada de 144 é 12.",
    ),
    "11": (
        "",
        "Português.",
        "",
    ),
    "12": (
        "A água ferve a 100 °C ao nível do mar.",
        "A água ferve a 100 graus Celsius ao nível do mar.",
        "100 °C ao nível do mar.",
    ),
}

DEMO_TOKEN_USAGE: dict[str, TokenUsage] = {
    "1": TokenUsage(28, 9),
    "2": TokenUsage(31, 10),
    "3": TokenUsage(29, 10),
    "4": TokenUsage(30, 12),
    "5": TokenUsage(34, 11),
    "6": TokenUsage(29, 10),
    "7": TokenUsage(28, 3),
    "8": TokenUsage(31, 11),
    "9": TokenUsage(27, 10),
    "10": TokenUsage(28, 2),
    "11": TokenUsage(30, 0),
    "12": TokenUsage(35, 13),
}

DEMO_INSTRUCTION_PASS_RATES: dict[str, tuple[float, float, float]] = {
    "1": (1.0, 1.0, 1.0),
    "2": (1.0, 1.0, 1.0),
    "3": (1.0, 1.0, 1.0),
    "4": (1.0, 1.0, 1.0),
    "5": (1.0, 1.0, 0.5),
    "6": (1.0, 1.0, 1.0),
    "7": (1.0, 1.0, 1.0),
    "8": (1.0, 1.0, 1.0),
    "9": (0.0, 1.0, 0.0),
    "10": (1.0, 1.0, 1.0),
    "11": (0.0, 0.0, 0.0),
    "12": (1.0, 1.0, 1.0),
}
