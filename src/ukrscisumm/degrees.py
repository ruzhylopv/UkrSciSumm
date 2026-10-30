"""Ukrainian academic degrees, specialty codes and specialized academic councils."""
import re

LEVELS = {'кандидата': 'candidate', 'доктора': 'doctor', 'доктора філософії': 'phd'}

# Specialty codes before 2016 (ВАК, «01.04.07»): the first two digits are the branch of science.
BRANCHES_OLD = {
    '01': 'фізико-математичні науки', '02': 'хімічні науки', '03': 'біологічні науки', '04': 'геологічні науки',
    '05': 'технічні науки', '06': 'сільськогосподарські науки', '07': 'історичні науки', '08': 'економічні науки',
    '09': 'філософські науки', '10': 'філологічні науки', '11': 'географічні науки', '12': 'юридичні науки',
    '13': 'педагогічні науки', '14': 'медичні науки', '15': 'фармацевтичні науки', '16': 'ветеринарні науки',
    '17': 'мистецтвознавство', '18': 'архітектура', '19': 'психологічні науки', '20': 'військові науки',
    '21': 'національна безпека', '22': 'соціологічні науки', '23': 'політичні науки',
    '24': 'фізичне виховання та спорт', '25': 'державне управління', '26': 'культурологія',
    '27': 'соціальні комунікації',
}
# Specialties since 2016 («091 Біологія»): the first two digits are the field of knowledge.
BRANCHES_NEW = {
    '01': 'Освіта/Педагогіка', '02': 'Культура і мистецтво', '03': 'Гуманітарні науки', '04': 'Богослов’я',
    '05': 'Соціальні та поведінкові науки', '06': 'Журналістика', '07': 'Управління та адміністрування',
    '08': 'Право', '09': 'Біологія', '10': 'Природничі науки', '11': 'Математика та статистика',
    '12': 'Інформаційні технології', '13': 'Механічна інженерія', '14': 'Електрична інженерія',
    '15': 'Автоматизація та приладобудування', '16': 'Хімічна та біоінженерія', '17': 'Електроніка та телекомунікації',
    '18': 'Виробництво та технології', '19': 'Архітектура та будівництво', '20': 'Аграрні науки та продовольство',
    '21': 'Ветеринарна медицина', '22': 'Охорона здоров’я', '23': 'Соціальна робота', '24': 'Сфера обслуговування',
    '25': 'Воєнні науки, національна безпека, безпека державного кордону', '26': 'Цивільна безпека', '27': 'Транспорт',
    '28': 'Публічне управління та адміністрування', '29': 'Міжнародні відносини',
}

DEGREE = re.compile(r'(кандидата|доктора)\s+(філософії|[\w-]+\s+наук)', re.I)
COUNCIL = re.compile(r'\b([ДКС]Ф?)\s*(\d{2}\.\d{3}\.\d{2,3})')


def nominative(degree_field):
    """«фізико-математичних наук» -> «фізико-математичні науки» (degree statements use the genitive)."""
    return re.sub(r'(\w)их\b', r'\1і', degree_field.lower()).replace('наук', 'науки').replace('наукии', 'науки')


def parse_degree(text, after=''):
    """(level, field) from «…кандидата історичних наук…»; field is None for «доктора філософії».
    `after` is a regex that must directly precede the degree, e.g. r'ступеня\\s+'. (None, None) if absent."""
    m = re.search(after + DEGREE.pattern, text, re.I)
    if not m: return None, None
    if m.group(2).lower() == 'філософії': return LEVELS['доктора філософії'], None
    return LEVELS[m.group(1).lower()], nominative(m.group(2))


def parse_council(text, after=''):
    """Normalized council code, «Д64.051.13» -> «Д 64.051.13»; None if absent."""
    m = re.search(after + COUNCIL.pattern, text)
    return f'{m.group(1)} {m.group(2)}' if m else None


def field_for_code(code):
    """(branch name, explanation) for a specialty code, old «07.00.01» or new «032»; (None, None) if unknown."""
    if not code: return None, None
    if '.' in code: return BRANCHES_OLD.get(code[:2]), f'specialty_code {code} (ВАК branch {code[:2]})'
    return BRANCHES_NEW.get(code[:2]), f'specialty_code {code} (field of knowledge {code[:2]})'
