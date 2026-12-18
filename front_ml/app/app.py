import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent  # the folder that holds app.py, preprocess.py and model.joblib
sys.path.insert(0, str(HERE))

from preprocess import (CONTACT, EDUCATION, JOBS, MARITAL, MONTHS, YES_NO,
                        features_for_model)

st.set_page_config(page_title="Term Deposit Predictor - Team 38", page_icon="📞",
                   layout="centered")


@st.cache_resource
def load_model():
    # The model is trained once in train_model.py and only loaded here (never retrained).
    return joblib.load(HERE / "model.joblib")


bundle = load_model()
model, columns = bundle["model"], bundle["columns"]

# --------------------------------------------------------------------------------------
# Texts in three languages. The model always receives the original English category
# values; only what the user sees is translated.
# --------------------------------------------------------------------------------------
T = {
    "EN": {
        "title": "Will this client open a term deposit?",
        "tag": "Bank call-centre assistant",
        "intro": "Enter the details of a bank client and the planned call. The app predicts, "
                 "<b>before the call is made</b>, whether the client is likely to subscribe to "
                 "a term deposit, so the call centre can decide whom to call first.",
        "lang": "Language", "dark": "Dark mode",
        "about": "About the model",
        "about_items": [
            ("🧠", "Model", "Support Vector Machine (RBF kernel, class-weighted)"),
            ("🗂️", "Data", "UCI Bank Marketing: 45,211 calls of a Portuguese bank"),
            ("🎯", "Test F1 (yes)", "0.456, baseline logistic regression 0.276"),
            ("🔎", "Recall", "finds 62 of every 100 real subscribers"),
            ("📞", "Efficiency", "about 2.8 calls per new customer instead of 8.5"),
            ("⏱️", "Not used", "call duration, because it is only known after the call"),
        ],
        "team": "Team 38",
        "client": "Client", "campaign_h": "This campaign", "prev_h": "Previous campaign",
        "age": "Age", "job": "Job", "marital": "Marital status", "education": "Education",
        "balance": "Average yearly balance (euros)", "default": "Has credit in default?",
        "housing": "Has a housing loan?", "loan": "Has a personal loan?",
        "contact": "Contact type", "month": "Month of the call", "day": "Day of the month",
        "calls": "Number of calls in this campaign (including this one)",
        "contacted": "The client was contacted in an earlier campaign",
        "poutcome": "Outcome of that campaign", "pdays": "Days since that contact",
        "previous": "Number of earlier contacts",
        "prev_note": "The three fields above are used only if the box is ticked. Otherwise the "
                     "client counts as never contacted before (as in the data: pdays = -1, "
                     "poutcome = unknown).",
        "predict": "📞  Predict",
        "yes_t": "Prediction: YES", "yes_s": "Likely to open a term deposit. Put this client "
                                             "near the top of the call list.",
        "no_t": "Prediction: NO", "no_s": "Unlikely to open a term deposit. Call clients with "
                                          "a 'yes' prediction first.",
        "score": "SVM score", "score_note": "Above 0 means 'yes', below 0 means 'no'. The "
                                            "further from 0, the surer the model.",
        "first_time": "This is a first-time contact. Our error analysis showed the model finds "
                      "only about half of first-time subscribers, so 'no' is less certain here.",
        "less_likely": "less likely", "more_likely": "more likely",
    },
    "RU": {
        "title": "Откроет ли этот клиент срочный вклад?",
        "tag": "Помощник банковского колл-центра",
        "intro": "Введите данные клиента банка и планируемого звонка. Приложение предсказывает "
                 "<b>ещё до звонка</b>, откроет ли клиент срочный вклад, чтобы колл-центр "
                 "решал, кому звонить в первую очередь.",
        "lang": "Язык", "dark": "Тёмная тема",
        "about": "О модели",
        "about_items": [
            ("🧠", "Модель", "метод опорных векторов (SVM, RBF-ядро, веса классов)"),
            ("🗂️", "Данные", "UCI Bank Marketing: 45 211 звонков португальского банка"),
            ("🎯", "F1 на тесте (да)", "0,456, базовая логистическая регрессия 0,276"),
            ("🔎", "Recall", "находит 62 из 100 реальных клиентов, открывших вклад"),
            ("📞", "Эффективность", "около 2,8 звонка на нового клиента вместо 8,5"),
            ("⏱️", "Не используется", "длительность звонка: её знают только после звонка"),
        ],
        "team": "Команда 38",
        "client": "Клиент", "campaign_h": "Текущая кампания", "prev_h": "Прошлая кампания",
        "age": "Возраст", "job": "Профессия", "marital": "Семейное положение",
        "education": "Образование", "balance": "Средний годовой баланс (евро)",
        "default": "Есть просроченный кредит?", "housing": "Есть ипотека?",
        "loan": "Есть потребительский кредит?", "contact": "Тип связи",
        "month": "Месяц звонка", "day": "День месяца",
        "calls": "Число звонков в этой кампании (включая этот)",
        "contacted": "Клиенту звонили в прошлой кампании",
        "poutcome": "Итог той кампании", "pdays": "Дней с того звонка",
        "previous": "Число прошлых звонков",
        "prev_note": "Три поля выше учитываются, только если стоит галочка. Иначе клиент "
                     "считается новым (как в данных: pdays = -1, poutcome = unknown).",
        "predict": "📞  Предсказать",
        "yes_t": "Прогноз: ДА", "yes_s": "Скорее всего откроет вклад. Поставьте клиента в "
                                         "начало списка звонков.",
        "no_t": "Прогноз: НЕТ", "no_s": "Скорее всего не откроет вклад. Сначала звоните "
                                        "клиентам с прогнозом «да».",
        "score": "Оценка SVM", "score_note": "Больше 0 означает «да», меньше 0 означает «нет». "
                                             "Чем дальше от 0, тем увереннее модель.",
        "first_time": "Это новый клиент. Анализ ошибок показал, что модель находит только "
                      "около половины новых клиентов, открывших вклад, поэтому «нет» здесь "
                      "менее надёжно.",
        "less_likely": "менее вероятно", "more_likely": "более вероятно",
    },
    "KZ": {
        "title": "Бұл клиент мерзімді салым аша ма?",
        "tag": "Банк колл-орталығының көмекшісі",
        "intro": "Банк клиенті мен жоспарланған қоңырау туралы мәліметтерді енгізіңіз. Қосымша "
                 "<b>қоңырауға дейін</b> клиенттің мерзімді салым ашу-ашпауын болжайды, "
                 "сондықтан колл-орталық алдымен кімге қоңырау шалу керегін шеше алады.",
        "lang": "Тіл", "dark": "Қараңғы режим",
        "about": "Модель туралы",
        "about_items": [
            ("🧠", "Модель", "тірек векторлар әдісі (SVM, RBF ядросы, класс салмақтары)"),
            ("🗂️", "Деректер", "UCI Bank Marketing: португал банкінің 45 211 қоңырауы"),
            ("🎯", "Тесттегі F1 (иә)", "0,456, базалық логистикалық регрессия 0,276"),
            ("🔎", "Recall", "салым ашқан 100 клиенттің 62-сін табады"),
            ("📞", "Тиімділік", "жаңа клиентке шамамен 2,8 қоңырау (8,5 орнына)"),
            ("⏱️", "Қолданылмайды", "қоңырау ұзақтығы: ол тек қоңыраудан кейін белгілі"),
        ],
        "team": "38-команда",
        "client": "Клиент", "campaign_h": "Ағымдағы науқан", "prev_h": "Алдыңғы науқан",
        "age": "Жасы", "job": "Кәсібі", "marital": "Отбасылық жағдайы",
        "education": "Білімі", "balance": "Орташа жылдық баланс (еуро)",
        "default": "Мерзімі өткен несиесі бар ма?", "housing": "Ипотекасы бар ма?",
        "loan": "Тұтынушылық несиесі бар ма?", "contact": "Байланыс түрі",
        "month": "Қоңырау айы", "day": "Айдың күні",
        "calls": "Осы науқандағы қоңыраулар саны (осы қоңырауды қоса)",
        "contacted": "Клиентке алдыңғы науқанда қоңырау шалынған",
        "poutcome": "Сол науқанның нәтижесі", "pdays": "Сол қоңыраудан бері өткен күн",
        "previous": "Бұрынғы қоңыраулар саны",
        "prev_note": "Жоғарыдағы үш өріс тек белгі қойылса ғана есептеледі. Әйтпесе клиент "
                     "жаңа болып саналады (деректердегідей: pdays = -1, poutcome = unknown).",
        "predict": "📞  Болжау",
        "yes_t": "Болжам: ИӘ", "yes_s": "Салым ашуы ықтимал. Бұл клиентті қоңырау тізімінің "
                                        "басына қойыңыз.",
        "no_t": "Болжам: ЖОҚ", "no_s": "Салым ашуы екіталай. Алдымен «иә» болжамы бар "
                                       "клиенттерге қоңырау шалыңыз.",
        "score": "SVM бағасы", "score_note": "0-ден жоғары «иә», 0-ден төмен «жоқ» дегенді "
                                             "білдіреді. 0-ден неғұрлым алыс болса, модель "
                                             "соғұрлым сенімді.",
        "first_time": "Бұл жаңа клиент. Қателерді талдау көрсеткендей, модель салым ашқан жаңа "
                      "клиенттердің тек жартысын табады, сондықтан мұндағы «жоқ» онша "
                      "сенімді емес.",
        "less_likely": "ықтималдығы төмен", "more_likely": "ықтималдығы жоғары",
    },
}

LABELS = {
    "EN": {"job": {"admin.": "admin", "blue-collar": "blue-collar worker",
                   "entrepreneur": "entrepreneur", "housemaid": "housemaid",
                   "management": "management", "retired": "retired",
                   "self-employed": "self-employed", "services": "services",
                   "student": "student", "technician": "technician",
                   "unemployed": "unemployed", "unknown": "unknown"},
           "marital": {"divorced": "divorced", "married": "married", "single": "single"},
           "education": {"primary": "primary", "secondary": "secondary",
                         "tertiary": "tertiary (university)", "unknown": "unknown"},
           "contact": {"cellular": "mobile phone", "telephone": "landline",
                       "unknown": "unknown"},
           "month": dict(zip(MONTHS, ["January", "February", "March", "April", "May", "June",
                                      "July", "August", "September", "October", "November",
                                      "December"])),
           "yn": {"no": "no", "yes": "yes"},
           "pout": {"success": "success", "failure": "failure", "other": "other"}},
    "RU": {"job": {"admin.": "администратор", "blue-collar": "рабочий",
                   "entrepreneur": "предприниматель", "housemaid": "домработница",
                   "management": "руководитель", "retired": "пенсионер",
                   "self-employed": "самозанятый", "services": "сфера услуг",
                   "student": "студент", "technician": "техник",
                   "unemployed": "безработный", "unknown": "неизвестно"},
           "marital": {"divorced": "в разводе", "married": "в браке", "single": "не в браке"},
           "education": {"primary": "начальное", "secondary": "среднее",
                         "tertiary": "высшее", "unknown": "неизвестно"},
           "contact": {"cellular": "мобильный", "telephone": "стационарный",
                       "unknown": "неизвестно"},
           "month": dict(zip(MONTHS, ["январь", "февраль", "март", "апрель", "май", "июнь",
                                      "июль", "август", "сентябрь", "октябрь", "ноябрь",
                                      "декабрь"])),
           "yn": {"no": "нет", "yes": "да"},
           "pout": {"success": "успех", "failure": "отказ", "other": "другое"}},
    "KZ": {"job": {"admin.": "әкімші", "blue-collar": "жұмысшы",
                   "entrepreneur": "кәсіпкер", "housemaid": "үй қызметшісі",
                   "management": "басшы", "retired": "зейнеткер",
                   "self-employed": "өзін-өзі жұмыспен қамтыған", "services": "қызмет көрсету",
                   "student": "студент", "technician": "техник",
                   "unemployed": "жұмыссыз", "unknown": "белгісіз"},
           "marital": {"divorced": "ажырасқан", "married": "некеде", "single": "некеде емес"},
           "education": {"primary": "бастауыш", "secondary": "орта",
                         "tertiary": "жоғары", "unknown": "белгісіз"},
           "contact": {"cellular": "ұялы телефон", "telephone": "стационарлық телефон",
                       "unknown": "белгісіз"},
           "month": dict(zip(MONTHS, ["қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым",
                                      "шілде", "тамыз", "қыркүйек", "қазан", "қараша",
                                      "желтоқсан"])),
           "yn": {"no": "жоқ", "yes": "иә"},
           "pout": {"success": "сәтті", "failure": "сәтсіз", "other": "басқа"}},
}

# --------------------------------------------------------------------------------------
# Sidebar: language and theme switches
# --------------------------------------------------------------------------------------
with st.sidebar:
    lang = st.radio("🌐", ["EN", "RU", "KZ"], horizontal=True, key="lang",
                    label_visibility="collapsed")
    dark = st.toggle("🌙  " + T[lang]["dark"], value=False, key="dark")

t, L = T[lang], LABELS[lang]

# --------------------------------------------------------------------------------------
# Design: bank colours (navy + gold), animated background, light and dark mode
# --------------------------------------------------------------------------------------
if dark:
    V = dict(bg1="#060b1a", bg2="#0d1a3a", bg3="#132b5e", card="rgba(17, 28, 56, 0.78)",
             text="#e8eefc", muted="#9fb0d6", border="rgba(120, 150, 220, 0.25)",
             input="#0f1b38", input_text="#e8eefc", accent="#f4c84a", accent2="#3d7bff",
             blob1="rgba(61, 123, 255, 0.35)", blob2="rgba(244, 200, 74, 0.22)",
             side="rgba(8, 14, 32, 0.92)", shadow="rgba(0, 0, 0, 0.45)")
else:
    V = dict(bg1="#eef3ff", bg2="#f8fbff", bg3="#e3ecff", card="rgba(255, 255, 255, 0.82)",
             text="#0b1f4d", muted="#53658f", border="rgba(11, 31, 77, 0.12)",
             input="#ffffff", input_text="#0b1f4d", accent="#c99a16", accent2="#1f5eff",
             blob1="rgba(31, 94, 255, 0.20)", blob2="rgba(240, 190, 50, 0.25)",
             side="rgba(255, 255, 255, 0.9)", shadow="rgba(11, 31, 77, 0.12)")

css = """
<style>
:root {
  --bg1: %(bg1)s; --bg2: %(bg2)s; --bg3: %(bg3)s; --card: %(card)s; --text: %(text)s;
  --muted: %(muted)s; --border: %(border)s; --input: %(input)s; --input-text: %(input_text)s;
  --accent: %(accent)s; --accent2: %(accent2)s; --blob1: %(blob1)s; --blob2: %(blob2)s;
  --side: %(side)s; --shadow: %(shadow)s;
}
/* Animated background: slow moving gradient + two floating light blobs */
.stApp {
  background: linear-gradient(-45deg, var(--bg1), var(--bg2), var(--bg3), var(--bg2));
  background-size: 400%% 400%%;
  animation: bgshift 22s ease infinite;
  color: var(--text);
}
.stApp::before, .stApp::after {
  content: ""; position: fixed; border-radius: 50%%; filter: blur(70px); z-index: 0;
  pointer-events: none;
}
.stApp::before { width: 420px; height: 420px; background: var(--blob1); top: -120px;
  left: -100px; animation: float1 18s ease-in-out infinite; }
.stApp::after { width: 360px; height: 360px; background: var(--blob2); bottom: -120px;
  right: -80px; animation: float2 20s ease-in-out infinite; }
@keyframes bgshift { 0%% {background-position: 0%% 50%%;} 50%% {background-position: 100%% 50%%;}
  100%% {background-position: 0%% 50%%;} }
@keyframes float1 { 0%%,100%% {transform: translate(0,0);} 50%% {transform: translate(120px, 90px);} }
@keyframes float2 { 0%%,100%% {transform: translate(0,0);} 50%% {transform: translate(-110px,-80px);} }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"], .main { position: relative; z-index: 1; }

/* Text colours */
.stApp, .stApp p, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--side); backdrop-filter: blur(12px);
  border-right: 1px solid var(--border); }
[data-testid="stSidebar"] * { color: var(--text); }

/* Hero header with a ringing phone */
.hero { display: flex; align-items: center; gap: 22px; padding: 26px 28px; margin-bottom: 18px;
  border-radius: 22px; background: linear-gradient(135deg, #0b1f4d 0%%, #1f5eff 100%%);
  box-shadow: 0 18px 40px var(--shadow); animation: fadeup .8s ease both; overflow: hidden;
  position: relative; }
.hero::after { content: ""; position: absolute; inset: 0;
  background: linear-gradient(110deg, transparent 30%%, rgba(255,255,255,.18) 50%%, transparent 70%%);
  transform: translateX(-100%%); animation: shine 5s ease-in-out infinite; }
@keyframes shine { 0%%, 60%% {transform: translateX(-100%%);} 100%% {transform: translateX(100%%);} }
.phone { position: relative; width: 74px; height: 74px; flex: 0 0 74px; border-radius: 50%%;
  background: #f4c84a; display: grid; place-items: center; font-size: 34px; }
.phone span { display: inline-block; animation: ring 2.4s ease-in-out infinite; }
.phone::before, .phone::after { content: ""; position: absolute; inset: 0; border-radius: 50%%;
  border: 2px solid #f4c84a; animation: wave 2.4s ease-out infinite; }
.phone::after { animation-delay: 1.2s; }
@keyframes ring { 0%%,40%%,100%% {transform: rotate(0);} 5%%,15%%,25%% {transform: rotate(-16deg);}
  10%%,20%%,30%% {transform: rotate(16deg);} }
@keyframes wave { 0%% {transform: scale(1); opacity: .9;} 100%% {transform: scale(1.9); opacity: 0;} }
.hero-text .tag { color: #f4c84a !important; font-size: 13px; letter-spacing: .12em;
  text-transform: uppercase; font-weight: 700; margin: 0 0 6px; }
.hero-text h1 { color: #ffffff !important; font-size: 30px; line-height: 1.15; margin: 0 0 8px;
  padding: 0; }
.hero-text p { color: #dbe6ff !important; margin: 0; font-size: 15px; }
.hero-text b { color: #ffffff !important; }

/* The form as a glass card */
[data-testid="stForm"] { background: var(--card); border: 1px solid var(--border) !important;
  border-radius: 22px; padding: 22px 24px; box-shadow: 0 14px 36px var(--shadow);
  backdrop-filter: blur(10px); animation: fadeup .9s .15s ease both; }
.section { display: flex; align-items: center; gap: 10px; margin: 6px 0 4px;
  font-size: 19px; font-weight: 700; color: var(--text); }
.section .dot { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--accent2), #6aa0ff); color: #fff; font-size: 17px; }

/* Inputs: same look in light and dark mode */
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] > div, [data-baseweb="input"] {
  background: var(--input) !important; color: var(--input-text) !important;
  border-color: var(--border) !important; border-radius: 12px !important; }
[data-baseweb="select"] * { color: var(--input-text) !important; }
[data-testid="stNumberInput"] button { background: var(--input) !important;
  color: var(--input-text) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {
  background: var(--input) !important; color: var(--input-text) !important; }
[data-baseweb="popover"] li:hover { background: var(--border) !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] { color: var(--muted) !important; }

/* Predict button: gold, with a soft pulse */
[data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, #f4c84a, #e0a71c) !important; color: #0b1f4d !important;
  border: none !important; border-radius: 14px !important; font-weight: 800 !important;
  font-size: 17px !important; padding: 12px 0 !important; animation: pulse 2.6s infinite;
  transition: transform .15s ease; }
[data-testid="stFormSubmitButton"] button p { color: #0b1f4d !important; font-weight: 800; }
[data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px) scale(1.01); }
@keyframes pulse { 0%% {box-shadow: 0 0 0 0 rgba(244,200,74,.55);}
  70%% {box-shadow: 0 0 0 14px rgba(244,200,74,0);} 100%% {box-shadow: 0 0 0 0 rgba(244,200,74,0);} }

/* Result card */
.result { border-radius: 22px; padding: 22px 24px; margin-top: 18px; display: flex; gap: 18px;
  align-items: center; animation: pop .55s cubic-bezier(.2,1.4,.4,1) both;
  box-shadow: 0 16px 38px var(--shadow); }
.result.yes { background: linear-gradient(135deg, #0f9d58, #36c47a); }
.result.no { background: linear-gradient(135deg, #c62f3b, #ef5a5f); }
.result .icon { font-size: 42px; width: 68px; height: 68px; flex: 0 0 68px; border-radius: 50%%;
  background: rgba(255,255,255,.22); display: grid; place-items: center; }
.result h2 { color: #fff !important; margin: 0 0 4px; font-size: 26px; padding: 0; }
.result p { color: #f3fff8 !important; margin: 0; }
.meter { background: var(--card); border: 1px solid var(--border); border-radius: 18px;
  padding: 16px 20px; margin-top: 14px; animation: fadeup .6s .2s ease both; }
.meter .row { display: flex; justify-content: space-between; font-size: 13px;
  color: var(--muted); }
.meter .bar { position: relative; height: 12px; border-radius: 8px; margin: 10px 0 8px;
  background: linear-gradient(90deg, #ef5a5f, #f4c84a 50%%, #36c47a); }
.meter .zero { position: absolute; left: 50%%; top: -4px; width: 2px; height: 20px;
  background: var(--text); opacity: .5; }
.meter .needle { position: absolute; top: -6px; width: 24px; height: 24px; border-radius: 50%%;
  background: #fff; border: 4px solid #0b1f4d; transform: translateX(-50%%);
  animation: slide 1s ease both; }
@keyframes slide { from {left: 50%%;} }
.meter b { color: var(--text); }
.note { margin-top: 12px; padding: 12px 16px; border-radius: 14px; font-size: 14px;
  background: var(--card); border-left: 4px solid var(--accent2); color: var(--text);
  animation: fadeup .6s .35s ease both; }

/* Sidebar facts */
.fact { display: flex; gap: 10px; padding: 10px 12px; margin-bottom: 8px; border-radius: 12px;
  background: var(--card); border: 1px solid var(--border); font-size: 13.5px; }
.fact .e { font-size: 18px; }
.fact b { display: block; color: var(--text); }
.fact span { color: var(--muted) !important; }
.team { font-size: 12px; color: var(--muted) !important; margin-top: 10px; line-height: 1.5; }

@keyframes fadeup { from {opacity: 0; transform: translateY(16px);} to {opacity: 1; transform: none;} }
@keyframes pop { from {opacity: 0; transform: scale(.85);} to {opacity: 1; transform: scale(1);} }
</style>
""" % V
st.markdown(css, unsafe_allow_html=True)


def html(markup):
    # Strip indentation so Markdown never turns the HTML into a code block.
    st.markdown("\n".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Sidebar content
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🏦 {t['about']}")
    st.markdown("".join(f'<div class="fact"><div class="e">{e}</div><div><b>{h}</b>'
                        f'<span>{d}</span></div></div>' for e, h, d in t["about_items"]),
                unsafe_allow_html=True)
    st.markdown(f'<div class="team">{t["team"]}: Askarbekkyzy Akzhainak, Tabyngalyyev Ylyas, '
                f'Kulibay Mirzaakhmet</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
html(f"""
<div class="hero">
  <div class="phone"><span>📞</span></div>
  <div class="hero-text">
    <p class="tag">🏦 {t['tag']}</p>
    <h1>{t['title']}</h1>
    <p>{t['intro']}</p>
  </div>
</div>
""")


def section(icon, text):
    st.markdown(f'<div class="section"><div class="dot">{icon}</div>{text}</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Form (starts with demo Example 1: a first-time client called in May -> NO)
# --------------------------------------------------------------------------------------
with st.form("client"):
    section("👤", t["client"])
    c1, c2 = st.columns(2)
    age = c1.slider(t["age"], 18, 95, 35)
    job = c2.selectbox(t["job"], JOBS, index=JOBS.index("blue-collar"),
                       format_func=lambda v: L["job"][v])
    marital = c1.selectbox(t["marital"], MARITAL, index=MARITAL.index("married"),
                           format_func=lambda v: L["marital"][v])
    education = c2.selectbox(t["education"], EDUCATION, index=EDUCATION.index("primary"),
                             format_func=lambda v: L["education"][v])
    balance = c1.number_input(t["balance"], min_value=-10000, max_value=120000, value=200,
                              step=100)
    default = c2.selectbox(t["default"], YES_NO, format_func=lambda v: L["yn"][v])
    housing = c1.selectbox(t["housing"], YES_NO, index=1, format_func=lambda v: L["yn"][v])
    loan = c2.selectbox(t["loan"], YES_NO, index=1, format_func=lambda v: L["yn"][v])

    section("📅", t["campaign_h"])
    c3, c4 = st.columns(2)
    contact = c3.selectbox(t["contact"], CONTACT, index=CONTACT.index("unknown"),
                           format_func=lambda v: L["contact"][v])
    month = c4.selectbox(t["month"], MONTHS, index=MONTHS.index("may"),
                         format_func=lambda v: L["month"][v])
    day = c3.slider(t["day"], 1, 31, 20)
    campaign = c4.number_input(t["calls"], min_value=1, max_value=63, value=5)

    section("🕘", t["prev_h"])
    contacted_before = st.checkbox(t["contacted"])
    c5, c6, c7 = st.columns(3)
    poutcome_prev = c5.selectbox(t["poutcome"], ["success", "failure", "other"],
                                 format_func=lambda v: L["pout"][v])
    pdays_prev = c6.number_input(t["pdays"], min_value=1, max_value=871, value=90)
    previous_prev = c7.number_input(t["previous"], min_value=1, max_value=275, value=1)
    st.caption(t["prev_note"])

    submitted = st.form_submit_button(t["predict"], type="primary", use_container_width=True)

# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
if submitted:
    if contacted_before:
        pdays, previous, poutcome = pdays_prev, previous_prev, poutcome_prev
    else:
        pdays, previous, poutcome = -1, 0, "unknown"

    raw = pd.DataFrame([dict(age=age, job=job, marital=marital, education=education,
                             default=default, balance=balance, housing=housing, loan=loan,
                             contact=contact, day=day, month=month, campaign=campaign,
                             pdays=pdays, previous=previous, poutcome=poutcome)])
    X = features_for_model(raw, columns)
    pred = int(model.predict(X)[0])
    score = float(model.decision_function(X)[0])

    if pred == 1:
        cls, icon, title, sub = "yes", "✅", t["yes_t"], t["yes_s"]
    else:
        cls, icon, title, sub = "no", "✖️", t["no_t"], t["no_s"]
    # Position of the needle: score -2 .. +2 mapped to 4% .. 96% of the bar
    pos = 50 + max(-2.0, min(2.0, score)) / 2.0 * 46
    html(f"""
<div class="result {cls}">
  <div class="icon">{icon}</div>
  <div><h2>{title}</h2><p>{sub}</p></div>
</div>
<div class="meter">
  <div class="row"><span>{t['less_likely']}</span><span>{t['score']}: <b>{score:+.2f}</b></span>
    <span>{t['more_likely']}</span></div>
  <div class="bar"><div class="zero"></div><div class="needle" style="left:{pos:.1f}%"></div></div>
  <div class="row"><span>{t['score_note']}</span></div>
</div>
""")
    if not contacted_before:
        st.markdown(f'<div class="note">💡 {t["first_time"]}</div>', unsafe_allow_html=True)
