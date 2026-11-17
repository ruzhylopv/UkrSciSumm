import re

LEVELS = {"кандидата": "candidate", "доктора": "doctor", "доктора філософії": "phd"}

BRANCHES_OLD = {
    "01": "фізико-математичні науки",
    "02": "хімічні науки",
    "03": "біологічні науки",
    "04": "геологічні науки",
    "05": "технічні науки",
    "06": "сільськогосподарські науки",
    "07": "історичні науки",
    "08": "економічні науки",
    "09": "філософські науки",
    "10": "філологічні науки",
    "11": "географічні науки",
    "12": "юридичні науки",
    "13": "педагогічні науки",
    "14": "медичні науки",
    "15": "фармацевтичні науки",
    "16": "ветеринарні науки",
    "17": "мистецтвознавство",
    "18": "архітектура",
    "19": "психологічні науки",
    "20": "військові науки",
    "21": "національна безпека",
    "22": "соціологічні науки",
    "23": "політичні науки",
    "24": "фізичне виховання та спорт",
    "25": "державне управління",
    "26": "культурологія",
    "27": "соціальні комунікації",
}
BRANCHES_NEW = {
    "01": "Освіта/Педагогіка",
    "02": "Культура і мистецтво",
    "03": "Гуманітарні науки",
    "04": "Богослов’я",
    "05": "Соціальні та поведінкові науки",
    "06": "Журналістика",
    "07": "Управління та адміністрування",
    "08": "Право",
    "09": "Біологія",
    "10": "Природничі науки",
    "11": "Математика та статистика",
    "12": "Інформаційні технології",
    "13": "Механічна інженерія",
    "14": "Електрична інженерія",
    "15": "Автоматизація та приладобудування",
    "16": "Хімічна та біоінженерія",
    "17": "Електроніка та телекомунікації",
    "18": "Виробництво та технології",
    "19": "Архітектура та будівництво",
    "20": "Аграрні науки та продовольство",
    "21": "Ветеринарна медицина",
    "22": "Охорона здоров’я",
    "23": "Соціальна робота",
    "24": "Сфера обслуговування",
    "25": "Воєнні науки, національна безпека, безпека державного кордону",
    "26": "Цивільна безпека",
    "27": "Транспорт",
    "28": "Публічне управління та адміністрування",
    "29": "Міжнародні відносини",
}

DEGREE = re.compile(r"(кандидата|доктора)\s+(філософії|[\w-]+\s+наук)", re.I)
COUNCIL = re.compile(r"\b([ДКС]Ф?)\s*(\d{2}\.\d{3}\.\d{2,3})")


def nominative(degree_field: str) -> str:
    """Turn the genitive of a degree statement into the nominative:
    «фізико-математичних наук» -> «фізико-математичні науки».

    Args:
        degree_field: Field of science in the genitive.

    Returns:
        The field in the nominative, lowercase.
    """
    nominative_field = re.sub(r"(\w)их\b", r"\1і", degree_field.lower())
    return nominative_field.replace("наук", "науки").replace("наукии", "науки")


def parse_degree(text: str, after: str = "") -> tuple[str | None, str | None]:
    """Find the degree in a text like «…кандидата історичних наук…».

    Args:
        text: Text to search.
        after: Regex that must directly precede the degree, e.g. r"ступеня\\s+".

    Returns:
        Level (candidate, doctor, phd) and field in the nominative; the field is None for
        «доктора філософії», both are None if there is no degree.
    """
    match = re.search(after + DEGREE.pattern, text, re.I)
    if not match:
        return None, None
    if match.group(2).lower() == "філософії":
        return LEVELS["доктора філософії"], None
    return LEVELS[match.group(1).lower()], nominative(match.group(2))


def parse_council(text: str, after: str = "") -> str | None:
    """Find a specialized council code and normalize it, «Д64.051.13» -> «Д 64.051.13».

    Args:
        text: Text to search.
        after: Regex that must directly precede the code.

    Returns:
        The normalized code, None if absent.
    """
    match = re.search(after + COUNCIL.pattern, text)
    return f"{match.group(1)} {match.group(2)}" if match else None


def field_for_code(code: str | None) -> tuple[str | None, str | None]:
    """Find the branch of science for a specialty code. Before 2016 (ВАК, «07.00.01») the first
    two digits are the branch of science; since 2016 («032») they are the field of knowledge.

    Args:
        code: Specialty code, old or new.

    Returns:
        Branch name and an explanation of how it was derived, (None, None) if unknown.
    """
    if not code:
        return None, None
    if "." in code:
        return BRANCHES_OLD.get(code[:2]), f"specialty_code {code} (ВАК branch {code[:2]})"
    return BRANCHES_NEW.get(code[:2]), f"specialty_code {code} (field of knowledge {code[:2]})"
