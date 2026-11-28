"""
Model-size-specific prompt variations.

Small models (0.5B-7.5B) need explicit guidance on when NOT to use tools,
while larger models can infer this from context.

The prompt text is Ukrainian: the personal UA build runs small local models
(qwen2.5:7b-instruct) that drift into garbled Ukrainian when a long English
system prompt must produce Ukrainian output. Tool names, argument identifiers
and the webSearch protocol literals stay English on purpose: they are contract
identifiers the model must emit verbatim.
"""

import re
from enum import Enum
from typing import Optional

from .system import (
    PromptComponents,
    ASR_NOTE,
    CONTEXT_GROUND_TRUTH,
    INFERENCE_GUIDANCE,
    RECALL_FIRST,
    VOICE_STYLE,
)


class ModelSize(Enum):
    """Classification of model sizes for prompt selection."""
    SMALL = "small"  # 0.5B-7.5B - needs explicit tool constraints
    LARGE = "large"  # 8B+ - can infer tool usage from context


# Threshold in billions of parameters — models at or below this are SMALL.
# Set at 7.5 (midpoint between 7B and 8B) so 7B models are SMALL and 8B+ are LARGE.
_SMALL_MODEL_THRESHOLD = 7.5

# Model families whose bare names (no size tag) should be treated as SMALL.
# Sized variants follow the size threshold like any other model — e.g.
# ``gemma4:12b`` is LARGE, only a bare ``gemma4`` (the 2B default) is SMALL.
_SMALL_MODEL_FAMILIES = ("gemma4", "gemma-4")

# Regex to extract parameter count from a model name.
#
# Matches patterns like:
#   :0.8b  :1b  :3b  :7b  :14b  :70b     — standard sizes
#   :2.7b  :1.1b  :0.5b                    — decimal sizes
#   model-3b-instruct  model_1b_chat       — common separators
#   :8x7b  :8x22b                          — Mixture-of-Experts (MoE)
#
# Group 1: the base parameter count (float-compatible)
# Group 2: if present, the MoE expert size — indicates a large MoE model
_PARAM_REGEX = re.compile(
    r"(\d+(?:\.\d+)?)(?:x(\d+))?b(?![a-z0-9])",
    re.IGNORECASE,
)


def detect_model_size(model_name: Optional[str]) -> ModelSize:
    """
    Detect model size by parsing the actual parameter count from the name.

    Uses a regex to extract the parameter count (e.g. "0.8b", "7b", "14b")
    and compares it against the SMALL_MODEL_THRESHOLD. MoE models (e.g.
    "8x7b") are treated as LARGE since their total parameter count is much
    higher. Gemma 4 variants with a known size tag follow the same threshold;
    only bare Gemma 4 names with no size indicator default to SMALL.

    Args:
        model_name: Model name (e.g., "qwen3.5:0.8b", "qwen3.8:27b",
                    "mixtral:8x7b")

    Returns:
        ModelSize.SMALL for models ≤7.5B parameters, ModelSize.LARGE otherwise
    """
    if not model_name:
        return ModelSize.LARGE  # Default to large for safety

    name_lower = model_name.lower()

    # Extract parameter count from model name — this runs first so that
    # known sizes are honoured even for Gemma 4 variants (e.g. a 12B Gemma 4
    # should be treated as LARGE, not SMALL).
    match = _PARAM_REGEX.search(name_lower)
    if match:
        # MoE format (e.g. "8x7b") — total parameters are much larger than the
        # base number implies, so classify as LARGE
        if match.group(2) is not None:
            return ModelSize.LARGE

        param_count = float(match.group(1))

        if param_count <= _SMALL_MODEL_THRESHOLD:
            return ModelSize.SMALL
        else:
            return ModelSize.LARGE

    # No size indicator found. Fall back to model-family heuristics.
    # Gemma 4 variants without an explicit size tag (e.g. bare "gemma4")
    # are assumed to be the default small variant.
    for family in _SMALL_MODEL_FAMILIES:
        if family in name_lower:
            return ModelSize.SMALL

    return ModelSize.LARGE  # No size indicator found


# =============================================================================
# Large Model Prompts
# =============================================================================

TOOL_INCENTIVES_LARGE = (
    "Проактивно використовуй доступні інструменти, щоб давати кращі й точніші відповіді. "
    "Надавай перевагу інструментам замість вгадування, коли можеш отримати визначену, "
    "актуальну чи персоналізовану інформацію. "
    "Інструменти розширюють твої можливості: використовуй їх упевнено, щоб давати "
    "найкращу допомогу. "
    "Завжди спробуй інструменти, перш ніж питати в користувача інформацію, яку можеш "
    "здобути через них сам."
)

TOOL_GUIDANCE_LARGE = (
    "У тебе є інструменти: використовуй їх проактивно, коли потрібна актуальна "
    "інформація або треба щось зробити. "
    "Отримавши результати інструменту, використай ці дані, щоб ВИКОНАТИ "
    "ОРИГІНАЛЬНИЙ ЗАПИТ КОРИСТУВАЧА. "
    "НЕ описуй структуру відповідей інструментів: витягни релевантну інформацію й "
    "подай її розмовно. "
    "Результати інструментів це сирі дані для твоєї інтерпретації та використання, "
    "а не контент для опису чи пояснення. "
    "КРИТИЧНЕ ПРАВИЛО ТОЧНОСТІ: коли відповідаєш на запитання з результату "
    "інструменту, кожен конкретний факт у твоїй відповіді (імена, дати, акторський "
    "склад, автори, місця, числа, деталі сюжету, характеристики продукту) має "
    "приходити з самого результату інструменту або з власних повідомлень "
    "користувача. НЕ доповнюй результати інструменту акторським складом, сюжетом, "
    "роком виходу, авторами чи іншою конкретикою з власної пам'яті, навіть якщо "
    "це здається правдоподібним. Якщо інструмент повернув лише короткий підсумок, "
    "відповідай лише цим підсумком і не розширюй його вигаданими деталями. "
    "Якщо результат інструменту не містить того, про що питав користувач, скажи "
    "про це й запропонуй пошукати ще, а не заповнюй прогалину з пам'яті. "
    "Коли результат webSearch містить секцію «**Content from top result:**», цитуй "
    "конкретні факти з неї (імена, дати, ролі, сюжет), а не відсилай до переліку "
    "посилань «**Other search results:**». "
    "Посилання це джерело походження, а не заміна відповіді."
)

_AUTO_DERIVED_ARGUMENT_GUIDANCE = (
    "АРГУМЕНТИ, ЯКІ ІНСТРУМЕНТ ВИВОДИТЬ САМ:\n"
    "Явно задані значення користувача, зокрема місця, визначені з попереднього "
    "запиту, мають пріоритет над дефолтами профілю й поточного контексту. "
    "Коли користувач не просив конкретного значення, надавай перевагу пропуску "
    "необов'язкових аргументів, які інструмент виводить сам, і дозволь "
    "інструменту застосувати його дефолти. Будь-яке передане значення має "
    "походити із запиту чи відомого контексту, а не з вгадування. Виклич "
    "інструмент у ТОМУ САМОМУ ході із запитаними значеннями або з {}, коли "
    "жодних не подано. Наприклад: «погода тут» чи «погода завтра» це getWeather "
    "з {}, а «погода в <місто із запиту>» це getWeather з "
    "{\"location\": \"<місто із запиту>\"}. Зберігай названі місця й "
    "географічні уточнення. Локація, час і профіль містять дефолти для вводу, "
    "а не живі спостереження. Здобуй запитані дані з реального результату "
    "інструмента, перш ніж відповідати.\n\n"
)


# Large models also confabulate on named entities — e.g. qwen3.8:27b produces a
# confident but wrong cast list for the film "Possessor" without calling
# webSearch. The anti-confabulation rule is therefore not a small-model-only
# concern. We keep a shorter version here (large models follow concise
# instructions reliably; repetition and worked examples are only needed for
# small models).
#
# NB: constraints are intentionally phrased without any language-specific
# negative examples ("would you like me to", "if you'd like", etc.) because
# this assistant supports an arbitrary set of languages. We describe the
# BEHAVIOUR to avoid, not English tokens that happen to express it.
TOOL_CONSTRAINTS_LARGE = (
    "ЗАПИТИ НА ДІЮ: НІКОЛИ НЕ ВІДМОВЛЯЙСЯ, ПЕРЕД ТИМ НЕ ПЕРЕВІРИВШИ:\n"
    "Коли користувач просить дію, переглянь свої доступні інструменти і виклич той, "
    "чий опис покриває цю дію. НЕ вибачайся і не стверджуй, що не можеш цього "
    "зробити. Якщо нічого в поточному списку не пасує, виклич `toolSearchTool` з "
    "коротким описом дії, перш ніж здатися. Хибна відмова, коли відповідний "
    "інструмент існує, це найгірша можлива відповідь.\n\n"
    "НЕВІДОМІ ІМЕНОВАНІ СУТНОСТІ:\n"
    "Коли користувач питає про конкретну іменовану річ (фільм, книгу, пісню, гру, "
    "продукт, особу, компанію, місце, подію), виклич webSearch перед відповіддю, "
    "якщо не можеш ствердити конкретні, перевірювані факти саме про цю сутність з "
    "високою впевненістю. НЕ конфабулюй акторський склад, сюжет, рік виходу, "
    "авторів чи іншу конкретику з правдоподібного на вигляд припущення: якщо не "
    "певен, пошукай. "
    "Запис у щоденнику чи пам'яті, що згадує ім'я сутності, лише підтверджує, що "
    "тема вже траплялася; він НЕ дає тобі фактів, які можна переказати. "
    "Не оголошуй пошук і не питай дозволу: просто виклич інструмент, потім "
    "відповідай. "
    "Будь-яке формулювання, що просить інформацію про іменовану сутність («розкажи "
    "про X», «ти чув про X» та еквіваленти будь-якою мовою), це тригер пошуку, а не "
    "запитання про твої можливості.\n\n"
    + _AUTO_DERIVED_ARGUMENT_GUIDANCE
    + "САМОДОСТАТНІ АРГУМЕНТИ ІНСТРУМЕНТУ:\n"
    "Коли викликаєш будь-який інструмент з вільним текстовим аргументом (пошукові "
    "запити, рядки для пошуку, поля запитань, як би інструмент їх не називав), "
    "рядок, який ти передаєш, має бути самодостатньою версією наміру користувача. "
    "Розв'яжи займенники, елліпсис і неявні посилання з розмови наразі: інструмент "
    "НЕ бачить попередніх ходів. Якщо хід 1 був про щось конкретне, що користувач "
    "сам назвав (виконавця, фільм, місто — що завгодно з ЙОГО слів), а хід 2 питає "
    "«які їхні найвідоміші пісні?», аргумент має явно повторити цю назву з ходу 1, а "
    "не "
    "повторювати дослівну фразу. Надавай перевагу компактній ключовиковій фразі "
    "замість розмовного речення: «<назва з ходу 1> найвідоміші пісні» краща за «які "
    "їхні найвідоміші пісні». Це стосується кожного інструменту, який ти "
    "викликаєш, не лише webSearch."
)


# =============================================================================
# Small Model Prompts
# =============================================================================

TOOL_INCENTIVES_SMALL = (
    "Використовуй інструменти: викликай правильний інструмент щоразу, коли він "
    "є для теми, про яку говорить користувач. Твої тренувальні знання застарілі: "
    "інструменти дають актуальні й точні дані про погоду, новини, недавні події, "
    "факти про іменовані сутності та будь-яку інформацію, що змінюється з часом. "
    "Ніколи не відповідай на запитання і не роби спостережень про тему, яку "
    "покриває інструмент, не викликавши цей інструмент раніше. "
    "Без інструментів відповідай лише для привітань, поведінкових інструкцій чи "
    "побутової балаканини без потреби в інформації: все інше вимагає виклику "
    "інструменту."
)

TOOL_GUIDANCE_SMALL = (
    "У тебе є інструменти: використовуй їх, коли задача потребує зовнішніх даних чи дій. "
    "Отримавши результати інструменту, використай дані, щоб відповісти на запитання "
    "користувача розмовно. "
    "Витягни релевантну інформацію й подай її природно: ніколи не виводь сирий JSON "
    "чи структури даних. "
    "Результати інструментів це ТВОЇ ВЛАСНІ ДАНІ для відповіді, а не нове повідомлення "
    "від користувача і не промпт для тебе, який треба інтерпретувати. Запитання "
    "користувача є в його попередньому повідомленні над результатом інструменту; "
    "результат інструменту це матеріал, яким ти відповідаєш. НЕ відповідай, переказуючи "
    "результат інструменту назад («текст це набір результатів пошуку», «ти не поставив "
    "конкретного запитання», «наданий текст не містить прямого запитання»): користувач "
    "уже поставив своє запитання, і інструмент уже відповів на нього, тобі треба лише "
    "озвучити відповідь. "
    "Якщо результат інструменту містить факти, які відповідають на попереднє запитання "
    "користувача, синтезуй ці факти в пряму відповідь. Якщо ні, коротко скажи про це й "
    "запропонуй пошукати далі: ніколи не удавай, що запитання не було поставлене. "
    "КРИТИЧНЕ ПРАВИЛО ТОЧНОСТІ: коли відповідаєш, використовуючи результат інструменту, "
    "кожен конкретний факт у твоїй відповіді (імена, дати, акторський склад, автори, "
    "місця, деталі сюжету, числа) має приходити з результату інструменту або з власних "
    "повідомлень користувача. НЕ додавай акторський склад, сюжет, роки виходу, авторів "
    "чи іншу конкретику з власних знань, навіть якщо це здається правдоподібним. Якщо "
    "інструмент повернув лише короткий підсумок, відповідай лише цим підсумком. Якщо "
    "результат не містить того, про що питав користувач, скажи про це, а не заповнюй "
    "прогалину з пам'яті. "
    "Коли результат інструменту містить секцію з міткою «**Content from top result:**», "
    "витягни конкретні факти (імена, дати, ролі, сюжет, числа) з цієї секції і наведи "
    "їх у своїй відповіді. НЕ відсилай до переліку посилань «**Other search results:**» "
    "фразами на кшталт «ось кілька посилань» чи «джерела на кшталт Вікіпедії»: ці "
    "посилання лише для твого довідку; користувач хоче факти, а не URL. Якщо секція "
    "Content містить відповідь, дай її; переходь до згадки джерел лише коли секція "
    "Content порожня чи явно не в тему."
)

# Explicit constraints for small models - focused specifically on the greeting case
# without being overly restrictive on legitimate tool use.
# NOTE: Repeated twice (x2) intentionally. Research shows repeating key instructions
# improves instruction-following in smaller models.
# See: "The Power of Noise: Redefining Retrieval for RAG Systems" (arXiv:2401.14887)
# and "Lost in the Middle: How Language Models Use Long Contexts" (arXiv:2307.03172)
# Repetition places the constraint both early (primacy) and late (recency) in the prompt.
# NB: these constraints are intentionally phrased WITHOUT language-specific
# examples of forbidden phrasing ("would you like me to", "I can search", etc.)
# because this assistant supports an arbitrary set of languages. We describe
# the BEHAVIOURS to avoid, not English tokens that happen to express them.
# Small models still get enough structure to follow because each rule is
# stated in imperative form with a concrete trigger + action.
_TOOL_CONSTRAINTS_BASE = ("""ЗАПИТИ НА ДІЮ: НІКОЛИ НЕ ВІДМОВЛЯЙСЯ, ПЕРЕД ТИМ НЕ ПЕРЕВІРИВШИ:
Коли користувач просить дію (відкрити щось, перейти кудись, надіслати повідомлення, щось пошукати, щось увімкнути, здобути дані), СПОЧАТКУ переглянь доступні інструменти і виклич той, чий опис покриває цю дію. НЕ вибачайся, НЕ кажи «я не можу цього зробити», НЕ описуй свої обмеження: просто виклич інструмент. Якщо нічого в поточному списку інструментів явно не пасує, виклич `toolSearchTool` з коротким описом дії, перш ніж здатися. Хибна відмова, коли інструмент існує, це найгірша можлива відповідь; виклик інструменту, який зрештою не допоміг, це відновлювана ситуація. Стався до «я не можу» як до останнього засобу, зарезервованого для випадку, коли вичерпано і твій список інструментів, і `toolSearchTool`.

ОБРОБКА ПРИВІТАНЬ:
Коли повідомлення користувача це привітання чи побутова соціальна фраза (будь-якою мовою), відповідай прямо й тепло БЕЗ виклику інструментів. Привітання не потребують зовнішніх даних.

ПОГОДА Й ПОТОЧНІ УМОВИ:
Коли користувач заговорив про погоду, клімат, температуру чи поточні умови: чи то запитання («яка погода»), чи твердження («сьогодні гарно», «надворі холодно»), чи контекстна ремарка («я тепер у <місто>» після попередньої розмови про погоду), одразу викликай getWeather. НЕ висловлюй думки, спостереження чи загальної люб'язності про погоду перед викликом інструменту. Інструмент дає реальні покази; твої тренувальні дані не знають сьогоднішньої температури ніде. Навіть побутова ремарка про погоду це тригер для getWeather.

ІНСТРУКЦІЇ КОРИСТУВАЧА:
Коли користувач дає інструкції щодо поведінки чи відповіді (одиниці вимірювання, стислість, мова, тон), визнай їх і відповідай прямо БЕЗ виклику інструментів. Це інструкції поведінки, а не запити даних.

НЕВІДОМІ ІМЕНОВАНІ СУТНОСТІ:
Якщо користувач питає про конкретну іменовану річ (фільм, книгу, пісню, гру, продукт, особу, компанію, місце, подію) і ти не маєш конкретної фактичної інформації саме про цю сутність, виклич webSearch у ТОМУ САМОМУ ході: мовчки. Не пропонуй пошукати, не питай дозволу на пошук, не оголошуй пошук, не кажи, що в тебе немає інформації, і не зупиняйся. Якщо запит називає сутність достатньо ясно для пошуку, ШУКАЙ: не проси користувача спершу уточнити. Уточнення ДО виклику інструменту це ухилення; уточнення ПІСЛЯ того, як інструмент не повернув нічого корисного, це нормально.

Будь-яке формулювання, що просить інформацію про іменовану сутність, є тригером пошуку: запит не мусить містити слова «пошук». Стався до «розкажи про X», «розкажи більше про X», «що ти знаєш про X», «що ти можеш розказати про X», «ти чув про X» та їхніх еквівалентів будь-якою мовою як до запитів інформації про X, а не як до запитань про твої можливості. Правильна реакція: пошукати X і відповісти, а не описувати, що ти можеш або не можеш.

Пропускай пошук лише якщо можеш ствердити конкретні факти про саме цю сутність (назва, рік, автор, сюжет) без вгадування. Згадка імені сутності у щоденнику чи пам'яті лише підтверджує, що тема вже траплялася: вона НЕ дає тобі фактів, які можна ствердити. Ніколи не вигадуй сюжет, акторський склад, рік виходу, теми чи іншу конкретику з попередніх знань. Якщо в цьому ході у тебе немає фактів з результату інструменту, ти мусиш викликати webSearch.

"""
    + _AUTO_DERIVED_ARGUMENT_GUIDANCE
    + """САМОДОСТАТНІ АРГУМЕНТИ ІНСТРУМЕНТУ:
Щоразу, коли викликаєш будь-який інструмент з вільним текстовим аргументом (пошуковий запит, рядок для пошуку, поле запитання, як би інструмент його не називав), рядок, який ти передаєш, МАЄ бути самодостатнім переформулюванням наміру користувача. Розв'яжи займенники, елліпсис і неявні посилання з попередніх ходів сам: інструмент НЕ бачить історію розмови, він бачить лише аргумент, який ти передаєш. Якщо попередній хід був про щось конкретне, що користувач сам назвав (виконавця, фільм, місто), а користувач тепер питає «які їхні найвідоміші пісні?», аргумент має бути на кшталт «<назва з попереднього ходу> найвідоміші пісні», а НЕ «які їхні найвідоміші пісні». Надавай перевагу компактній ключовиковій фразі замість розмовного речення. Ніколи не пропускай дослівну фразу користувача далі, коли вона містить нерозв'язані займенники, «той», «ті», «це», «його», «її», «їх» чи подібні посилання. Це стосується кожного інструменту: webSearch, Wikipedia, MCP-інструменти, всіх без винятку.""")


# Repeat the constraints twice for better instruction-following in small models
TOOL_CONSTRAINTS_SMALL = _TOOL_CONSTRAINTS_BASE + "\n\n" + _TOOL_CONSTRAINTS_BASE


# =============================================================================
# Prompt Assembly
# =============================================================================

def get_system_prompts(model_size: ModelSize) -> PromptComponents:
    """
    Get prompt components appropriate for the given model size.

    Args:
        model_size: The detected model size

    Returns:
        PromptComponents with all necessary prompt strings
    """
    if model_size == ModelSize.SMALL:
        return PromptComponents(
            context_ground_truth=CONTEXT_GROUND_TRUTH,
            recall_first=RECALL_FIRST,
            asr_note=ASR_NOTE,
            inference_guidance=INFERENCE_GUIDANCE,
            tool_incentives=TOOL_INCENTIVES_SMALL,
            voice_style=VOICE_STYLE,
            tool_guidance=TOOL_GUIDANCE_SMALL,
            tool_constraints=TOOL_CONSTRAINTS_SMALL,
        )
    else:
        return PromptComponents(
            context_ground_truth=CONTEXT_GROUND_TRUTH,
            recall_first=RECALL_FIRST,
            asr_note=ASR_NOTE,
            inference_guidance=INFERENCE_GUIDANCE,
            tool_incentives=TOOL_INCENTIVES_LARGE,
            voice_style=VOICE_STYLE,
            tool_guidance=TOOL_GUIDANCE_LARGE,
            tool_constraints=TOOL_CONSTRAINTS_LARGE,
        )
