import streamlit as st
import fitz
import spacy
import re
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import networkx as nx
from itertools import combinations
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
from collections import Counter
import numpy as np
import nltk
from io import BytesIO
import zipfile
from tqdm import tqdm

# Imports para resumen
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer # Puedes probar con LsaSummarizer, LexRankSummarizer, etc.
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words


nltk.download('punkt')
nltk.download('punkt_tab')

# ====== Inicialización ======
st.set_page_config(page_title="Análisis NLP en Español", layout="wide")
st.title("🧠 Análisis NLP de Texto en Español (PDF)")

# Cargar modelos
nlp = spacy.load("es_core_news_sm")
stopwords_spacy = nlp.Defaults.stop_words # Get spaCy stopwords

try:
    from pysentimiento import create_analyzer
    analyzer = create_analyzer(task="sentiment", lang="es")
    usar_pysentimiento = True
except:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    usar_pysentimiento = False # Corregido el nombre de la variable

# Mapping for spaCy NER labels to Spanish
ner_label_map_es = {
    "PER": "Persona",
    "ORG": "Organización",
    "LOC": "Lugar",
    "MISC": "Varios",
    # Add other relevant spaCy labels if needed
    "GPE": "Entidad Geopolítica",
    "NORP": "Nacionalidades, Grupos Religiosos o Políticos",
    "FAC": "Instalación",
    "ORG": "Organización",
    "GPE": "Entidad Geopolítica",
    "LOC": "Lugar",
    "PRODUCT": "Producto",
    "EVENT": "Evento",
    "WORK_OF_ART": "Obra de Arte",
    "LAW": "Ley",
    "LANGUAGE": "Idioma",
    "DATE": "Fecha",
    "TIME": "Hora",
    "PERCENT": "Porcentaje",
    "MONEY": "Dinero",
    "QUANTITY": "Cantidad",
    "ORDINAL": "Ordinal",
    "CARDINAL": "Cardinal",
}

# Mapping for spaCy POS tags to Spanish
pos_label_map_es = {
    "ADJ": "Adjetivo",
    "ADP": "Adposición",
    "ADV": "Adverbio",
    "AUX": "Auxiliar",
    "CCONJ": "Conjunción Coordinante",
    "DET": "Determinante",
    "INTJ": "Interjección",
    "NOUN": "Sustantivo",
    "NUM": "Número",
    "PART": "Partícula",
    "PRON": "Pronombre",
    "PROPN": "Nombre Propio",
    "PUNCT": "Puntuación",
    "SCONJ": "Conjunción Subordinante",
    "SYM": "Símbolo",
    "VERB": "Verbo",
    "X": "Otro",
    "SPACE": "Espacio",
}


# ====== Funciones ======
def clean_text(text):
    text = text.replace('\n', ' ')
    text = text.replace('\r', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('“','"').replace('”','"').replace("—","-")
    text = re.sub(r'[^\x00-\x7FÀ-ÿ\u00f1\u00d1¿¡·,.;:()?¡!\'\"\-áéíóúÁÉÍÓÚñÑ ]+', '', text)
    return text.strip()

def extract_text_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def analyze_text(text):
    doc = nlp(text)
    stopwords = nlp.Defaults.stop_words
    lemmas = [t.lemma_.lower() for t in doc if t.is_alpha and t.lemma_.lower() not in stopwords]
    return doc, lemmas

# ====== Carga de archivo ======
st.sidebar.header("📂 Cargar archivo PDF")
uploaded_file = st.sidebar.file_uploader("Selecciona un PDF", type=["pdf"])

if uploaded_file:
    with st.spinner("Extrayiendo texto..."):
        text = extract_text_from_pdf(uploaded_file)
        text = clean_text(text)
        st.success(f"Texto extraído. Longitud: {len(text)} caracteres.")
        # Change text preview length to 500 characters
        st.text_area("Vista previa del texto", text[:500], height=200)

    if st.button("🔍 Ejecutar análisis completo"):
        with st.spinner("Procesando texto con spaCy..."):
            doc, lemmas = analyze_text(text)
            oraciones = [sent.text for sent in doc.sents if sent.text.strip()]
            st.write(f"**Total de oraciones:** {len(oraciones)}")
            st.write(f"**Total de lemas:** {len(lemmas)}")

        # ====== Diversidad Léxica (TTR) ======
        st.subheader("🔢 Diversidad Léxica (Type-Token Ratio)")
        total_lemmas = len(lemmas)
        unique_lemmas = len(set(lemmas))
        if total_lemmas > 0:
            ttr = unique_lemmas / total_lemmas
        else:
            ttr = 0

        st.write(f"**Número total de lemas:** {total_lemmas}")
        st.write(f"**Número de lemas únicos:** {unique_lemmas}")
        st.write(f"**Type-Token Ratio (TTR):** {ttr:.4f}")

        # Simple interpretation based on TTR value (thresholds are illustrative)
        if ttr > 0.7:
            st.write("**Interpretación:** Alta diversidad léxica (vocabulario variado).")
        elif ttr > 0.5:
             st.write("**Interpretación:** Diversidad léxica moderada.")
        else:
             st.write("**Interpretación:** Baja diversidad léxica (vocabulario más repetitivo).")


        # ====== Resumen de texto ======
        st.subheader("📝 Resumen de texto")
        # Usar PlaintextParser con el texto limpio y el idioma español
        parser_summary = PlaintextParser(text, Tokenizer("spanish"))
        # Usar el stemmer para español
        stemmer_summary = Stemmer("spanish")
        # Usar el resumidor LSA
        summarizer_lsa = LsaSummarizer(stemmer_summary)
        # Opcional: añadir stop words específicas para español
        summarizer_lsa.stop_words = get_stop_words("spanish")
        # Generar resumen (ej. con 3 oraciones)
        num_sentences_summary = st.slider("Número de oraciones en el resumen", 1, 10, 3)
        resumen_texto = summarizer_lsa(parser_summary.document, num_sentences_summary)
        st.write("--- Resumen ---")
        for sentence in resumen_texto:
            st.write(str(sentence))


        # ====== Frecuencias de Lemas ======
        st.subheader("📊 Frecuencia de lemas")
        frecuencias = Counter(lemmas)
        df_lemmas = pd.DataFrame(frecuencias.items(), columns=["lema", "frecuencia"]).sort_values(by="frecuencia", ascending=False)
        # Filter out stopwords from the DataFrame
        df_lemmas = df_lemmas[~df_lemmas['lema'].isin(stopwords_spacy)]

        st.dataframe(df_lemmas.head(20))

        fig, ax = plt.subplots(figsize=(8,5))
        top = df_lemmas.head(5) # Changed from 30 to 5
        ax.barh(top["lema"][::-1], top["frecuencia"][::-1])
        ax.set_title("Top 5 lemas (sin stopwords)") # Updated title
        st.pyplot(fig)

        # Generate wordcloud from filtered frequencies
        wc = WordCloud(width=1200, height=600, background_color="white").generate_from_frequencies(dict(zip(df_lemmas['lema'], df_lemmas['frecuencia'])))
        st.image(wc.to_array(), caption="Nube de palabras (sin stopwords)") # Updated caption

        # ====== Frecuencia de Clases Gramaticales (POS Tagging) ======
        st.subheader("🔤 Frecuencia de Clases Gramaticales (POS)")
        # Assuming doc object is available and processed
        pos_counts = pd.DataFrame([(t.text, t.lemma_, t.pos_) for t in doc if t.is_alpha], columns=["token","lema","POS"])['POS'].value_counts().reset_index()
        pos_counts.columns = ['POS', 'Frecuencia']
        st.dataframe(pos_counts)

        fig_pos, ax_pos = plt.subplots(figsize=(12, 6))
        # Use the Spanish mapping for plotting
        spanish_pos_labels = [pos_label_map_es.get(pos, pos) for pos in pos_counts['POS']]
        ax_pos.bar(spanish_pos_labels, pos_counts['Frecuencia'])
        ax_pos.set_title('Frecuencia de Clases Gramaticales (POS)')
        ax_pos.set_xlabel('Clase Gramatical (POS)')
        ax_pos.set_ylabel('Frecuencia')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig_pos)

        # Interpretation of POS frequency
        st.write("--- Interpretación de Frecuencia de Clases Gramaticales ---")
        total_tokens_alpha = sum(pos_counts['Frecuencia'])
        if total_tokens_alpha > 0:
            for index, row in pos_counts.iterrows():
                pos_tag = row['POS']
                frequency = row['Frecuencia']
                percentage = (frequency / total_tokens_alpha) * 100
                spanish_label = pos_label_map_es.get(pos_tag, pos_tag)

                if pos_tag == 'NOUN' and percentage > 20: # Example threshold
                    st.write(f"**Alta concentración de Sustantivos ({percentage:.1f}%):** El texto probablemente se centra en personas, lugares, cosas o conceptos.")
                elif pos_tag == 'VERB' and percentage > 15: # Example threshold
                     st.write(f"**Alta concentración de Verbos ({percentage:.1f}%):** El texto puede ser muy narrativo o enfocado en acciones.")
                elif pos_tag == 'ADJ' and percentage > 10: # Example threshold
                    st.write(f"**Alta concentración de Adjetivos ({percentage:.1f}%):** El texto podría ser muy descriptivo.")
                # Add more interpretations for other POS tags if desired


        # ====== POS y NER (Tabla de Entidades) ======
        st.subheader("🔤 Entidades Nombradas (NER)")
        # Map NER labels to Spanish before creating DataFrame
        entidades = [(ent.text, ner_label_map_es.get(ent.label_, ent.label_)) for ent in doc.ents]
        df_ner = pd.DataFrame(entidades, columns=["entidad","tipo"])
        st.dataframe(df_ner.head(20))

        # ====== N-gramas ======
        st.subheader("🧩 N-gramas (bigramas)")
        tokens = [t for t in word_tokenize(text.lower()) if t.isalpha()]
        bigrams = list(ngrams(tokens, 2))
        bigram_freq = Counter(bigrams)
        df_bigrams = pd.DataFrame([" ".join(k) for k in bigram_freq.keys()], columns=["bigrama"])
        df_bigrams["frecuencia"] = list(bigram_freq.values())
        df_bigrams = df_bigrams.sort_values(by="frecuencia", ascending=False)
        st.dataframe(df_bigrams.head(20))

        # ====== Coocurrencias ======
        st.subheader("🔗 Red de coocurrencias")
        cooc = Counter()
        for sent in nlp(text).sents:
            toks = [tok.lemma_.lower() for tok in sent if tok.is_alpha and not tok.is_stop]
            for a,b in combinations(set(toks), 2):
                cooc[tuple(sorted([a,b]))] += 1
        G = nx.Graph([(a,b,{"weight":c}) for (a,b),c in cooc.items() if c >= 3])
        st.write(f"Nodos: {G.number_of_nodes()}, Aristas: {G.number_of_edges()}")
        plt.figure(figsize=(10,8))
        pos = nx.spring_layout(G, k=0.5)
        nx.draw(G, pos, with_labels=True, node_size=40, font_size=7)
        st.pyplot(plt)


        # ====== Sentimiento General ======
        st.subheader("💬 Análisis de sentimiento General")
        if usar_pysentimiento:
            r = analyzer.predict(text)
            # Map pysentimiento labels to Spanish
            label_map = {'POS': 'Positivo', 'NEG': 'Negativo', 'NEU': 'Neutro'}
            st.write(f"**Sentimiento general:** {label_map.get(r.output, r.output)}")
        else: # Corrected the condition here
             vs = analyzer.polarity_scores(text)
             label = "Positivo" if vs["compound"] > 0.05 else "Negativo" if vs["compound"] < -0.05 else "Neutro"
             st.write(f"**Sentimiento general:** {label}")

        # ====== Evolución del Sentimiento por Oración ======
        st.subheader("📈 Evolución del Sentimiento por Oración")
        oraciones_sentimiento = []
        for s in oraciones: # Use the already extracted sentences
            if usar_pysentimiento:
                r = analyzer.predict(s)
                oraciones_sentimiento.append({"oracion": s, "label": r.output, "probs": r.probas})
            else:
                vs = analyzer.polarity_scores(s)
                oraciones_sentimiento.append({"oracion": s, "label": "POS" if vs["compound"] > 0.05 else "NEG" if vs["compound"] < -0.05 else "NEU", "probs": vs})

        df_sent_oraciones = pd.DataFrame(oraciones_sentimiento)

        # Calculate average sentiment in windows
        ventana = 10 # Adjust the window size as needed
        compuestos_evolucion = []
        # Calculate x-axis values as percentage of text
        x_axis_percentage = []
        total_oraciones = len(df_sent_oraciones)
        for i in range(0, total_oraciones, ventana):
            grupo = df_sent_oraciones.iloc[i:i+ventana]
            if usar_pysentimiento:
                mapping = {'POS':1, 'NEU':0, 'NEG':-1}
                scores = grupo['label'].map(mapping).fillna(0).values
                if len(scores)>0:
                    compuestos_evolucion.append(np.mean(scores))
            else:
                scores = [row['probs']['compound'] if isinstance(row['probs'], dict) else 0 for row in grupo.to_dict('records')]
                if len(scores)>0:
                    compuestos_evolucion.append(np.mean(scores))
            # Calculate percentage for the end of the current window
            percentage = ((i + len(grupo)) / total_oraciones) * 100
            x_axis_percentage.append(percentage)


        # Plot the sentiment evolution
        fig, ax = plt.subplots(figsize=(10,4))
        # Use percentage for x-axis
        ax.plot(x_axis_percentage, compuestos_evolucion, marker='o')
        ax.set_title('Evolución promedio de sentimiento (por ventanas de {} oraciones)'.format(ventana))
        ax.set_xlabel('Porcentaje del texto (%)') # Updated xlabel
        ax.set_ylabel('Sentimiento') # Changed ylabel to Sentimiento
        ax.grid(True)

        # Set y-axis ticks and labels to represent sentiment categories
        if usar_pysentimiento:
             ax.set_yticks([-1, 0, 1])
             ax.set_yticklabels(['Negativo', 'Neutro', 'Positivo'])
             ax.set_ylim(-1.1, 1.1) # Adjust y-axis limits slightly
        else: # For VADER, scale the labels to the compound score range
            ax.set_yticks([-1, 0, 1]) # Use -1, 0, 1 as representative points for VADER compound scores
            ax.set_yticklabels(['Negativo', 'Neutro', 'Positivo'])
            ax.set_ylim(-1.1, 1.1) # VADER compound scores are between -1 and 1


        st.pyplot(fig) # Display the plot in Streamlit


        # ====== ZIP descargable ======
        st.subheader("📦 Descargar resultados")
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("lemmas_frecuencia.csv", df_lemmas.to_csv(index=False))
            zf.writestr("pos_tags.csv", df_pos.to_csv(index=False))
            zf.writestr("entidades_ner.csv", df_ner.to_csv(index=False))
            zf.writestr("bigrams.csv", df_bigrams.to_csv(index=False))
            # Ya no guardamos sentimientos por oración en el zip por defecto, solo el general si se quiere
            # zf.writestr("sentimientos_por_oracion.csv", df_sent_oraciones.to_csv(index=False))
        st.download_button("⬇️ Descargar ZIP", buffer.getvalue(), "resultados_nlp.zip", "application/zip")

else:
    st.info("Por favor sube un PDF para comenzar el análisis.")
