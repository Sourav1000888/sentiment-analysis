import streamlit as st
import nltk
from keras.models import load_model
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk import word_tokenize
from keras.preprocessing.sequence import pad_sequences

@st.cache_resource
def model_loading():
    model = load_model('tweetsentiment_model.h5')
    tokenizer = joblib.load('token.pkl', 'rb')
    return model, tokenizer

model, tokenizer = model_loading()

# Custom CSS for better design
st.markdown("""
    <style>
    .main {
        background-color: black;
        padding: 20px;
        border-radius: 10px;
    }
    .title {
        color: #1f77b4;
        text-align: center;
        font-size: 2.5em;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        color: white;
        margin-bottom: 30px;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
        font-size: 1.2em;
        font-weight: bold;
        border:2px;
        border-color:green;
    }
    .positive {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .negative {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .neutral {
        background-color: #fff3cd;
        color: #856404;
        border: 1px solid #ffeaa7;
    }
    </style>
""", unsafe_allow_html=True)

# Streamlit UI

def Contractions_transform(text):
    l = []
    for i in text:
        l.append(i)
    return ''.join(l)

def preprocess_text(text):
    # Lowercase + remove URLs + mentions + hashtags + extra spaces
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z0-9]", " ", text)
    text = re.sub(r'\s+', ' ', text)
    return "".join(text)
        

dic = {
    'LOL' :	'Laughing Out Loud',
    'BRB' : 'Be Right Back',
    'IDK' : 'I Don’t Know',
    'OMG' :	'Oh My God',
    'TTYL' : 'Talk To You Later',
    'BTW' :	'By The Way',
    'IMO' :	'In My Opinion',
    'AFK' : 'away from the keyboard',
    'ASAP' : 'as soon as possible',
    'BBL' : 'be back later',
    'BRB' : 'be right back',
    'BTW' : 'by the way',
    'CUL8R' : 'see you later',
    'CYA' : 'see ya',
    'DND' : 'do not disturb',
    'FOMO' : 'fear of missing out',
    'FWIW' : 'for what it’s worth',
    'FYI' : 'for your information',
    'GG' : 'good game',
    'GTG' : 'got to go',
    'HBD' : 'happy birthday',
    'ICYMI' : 'in case you missed it',
    'IDC' : 'I don’t care',
    'IDK' : 'I don’t know',
    'IMHO' : 'in my humble opinion',
    'IMO' : 'in my opinion',
    'IRL' : 'in real life',
    'JK' : 'just kidding',
    'LMAO' : 'laughing my ass off',
    'LOL' : 'laugh out loud',
    'MIRL' : 'meet in real life',
    'MYOB' : 'mind your own business',
    'NBD' : 'no big deal',
    'NFS' : 'not for sale',
    'NLT' : 'no later than',
    'NM' : 'not much',
    'NP' : 'no problem',
    'NRN' : 'no response needed',
    'NVM' : 'never mind',
    'OMG' : 'oh my god',
    'OTOH' : 'on the other hand',
    'POV' : 'point of view',
    'ROFL' : 'rolling on the floor laughing',
    'SMH' : 'shaking my head',
    'TIA' : 'thanks in advance',
    'TMI' : 'too much information',
    'TTYL' : 'talk to you later',
    'TY' : 'thank you',
    'WTF' : 'what the f***',
    'WYSIWYG' : 'what you see is what you get',
    'YOLO' : 'you only live once',
    'YW' : 'you’re welcome',
    '2moro' : 'tomorrow',
    '2nite' : 'tonight',
    '4ever' : 'forever',
    'B4' : 'before',
    'B4N' : 'bye for now',
    'RT': 'retweet',
    'MT': 'modified tweet',
    'DM': 'direct message',
    'TL': 'timeline',
    'OOTD': 'outfit of the day',
    'ICYDK': 'in case you didn’t know',
    'IMO': 'in my opinion',
    'IKR': 'I know right',
    'TFW': 'that feeling when',
    'RN': 'right now',
    'TBH': 'to be honest',
    'BTS': 'behind the scenes',
    'GOAT': 'greatest of all time',
    'STAN': 'overly obsessed fan',
    'SUS': 'suspicious',
    'VIBES': 'feel mood',
    'NO CAP': 'no lie',
    'CAP': 'lie',
    'FAM': 'friends family',
    'BESTIE': 'best friend',
    'HYPE': 'excitement'
}
more_slang = {
    'ATS': 'at this stage',
    'OOMF': 'one of my followers',
    'OOMFIE': 'one of my followers friendly',
    'IYKYK': 'if you know you know',
    'NSFW': 'not safe for work',
    'NSFL': 'not safe for life',
    'PFP': 'profile picture',
    'QRT': 'quote retweet',
    'OP': 'original poster',
    'CRINGE': 'embarrassing',
}

dic.update(more_slang)

more_twitter_slang = {
    'YAP': 'talk too much',
    'YAPPING': 'talking nonsense',
    'COOKING': 'doing something impressive',
    'AURA': 'confidence presence',
    'AURA POINTS': 'respect gained',
    'REAL': 'true relatable',
    'NAH FR': 'no, for real',
    'FRFR': 'for real for real',
    'ONG': 'on God',
    'BFFR': 'be f***ing for real',
}

dic.update(more_twitter_slang)

def slang_transform(text):
    new_text = []
    for i in text.split():
        if i.upper() in dic.keys():
            new_text.append(dic[i.upper()])
        else:
            new_text.append(i)

    return ' '.join(new_text)

# word normalize
def normalize_repeated_chars(text):
    return re.sub(r'(.)\1{2,}', r'\1\1', text)



def remove_stop_word(text):
    negative_words = {'not', 'no', 'but', 'never', 'none', 'very', 'too', 
                      'barely', 'cannot', 'couldn'}
    new_list = set(stopwords.words('english')) - negative_words

    l = []
    for i in text.split():
        if i not in new_list:
            l.append(i)
        else:
            pass
    return ' '.join(l)

# Stemming
def stemming(text):
    ps = PorterStemmer()
    return " ".join([ps.stem(word) for word in word_tokenize(text)])


def input_sequence(text):
    token_text = tokenizer.texts_to_sequences([text])   
    padding = pad_sequences(token_text, maxlen=100, padding='pre')
    return padding


# st.set_page_config(page_title="Sentiment Analyzer", page_icon="😊", layout="centered")

st.markdown('<div class="title">😊 Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter text like a tweet or message, and discover its sentiment!</div>', unsafe_allow_html=True)

# Layout with columns for input and button
# col1, col2 = st.columns([3, 1])

# with col1:
text = st.text_area("Enter your text here:", height=120, placeholder="e.g., I love this sunny day.")
# Analyze on button click

if st.button("🔍 Analyze", use_container_width=True):
    if text.strip() == '':
        st.warning("⚠️ Please enter some text to analyze!")
    else:
        res = Contractions_transform(text)
        res = preprocess_text(res)
        res = slang_transform(res)
        res = normalize_repeated_chars(res)
        res = remove_stop_word(res)
        res = stemming(res)
        res = input_sequence(res)

        prediction = model.predict(res)
        sentiment = 'Positive' if prediction > 0.5 else 'Negative'
            
        # Display result in a styled box
        st.markdown(f'<div class="result-box">Sentiment: {sentiment}</div>', unsafe_allow_html=True)
            
