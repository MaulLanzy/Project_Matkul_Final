import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob

KEYWORD_MAPPING = {
    "menggambar": "desain visual art seni fotografi kreatif sketsa ilustrasi grafis",
    "gambar": "desain visual art seni fotografi kreatif sketsa ilustrasi grafis",
    "seni": "desain visual art seni fotografi kreatif sketsa ilustrasi grafis",
    "jualan": "marketing bisnis manajemen pemasaran retail sales perdagangan kewirausahaan entrepreneur",
    "dagang": "marketing bisnis manajemen pemasaran retail sales perdagangan kewirausahaan entrepreneur",
    "bisnis": "marketing bisnis manajemen pemasaran retail sales perdagangan kewirausahaan entrepreneur",
    "ngoding": "teknologi informasi sistem komputer data algoritma programming python web software aplikasi digital",
    "coding": "teknologi informasi sistem komputer data algoritma programming python web software aplikasi digital",
    "komputer": "teknologi informasi sistem komputer data algoritma programming python web software aplikasi digital",
    "hitung": "akuntansi statistika matematika ekonomi keuangan pajak finance analisis",
    "angka": "akuntansi statistika matematika ekonomi keuangan pajak finance analisis",
    "jalan-jalan": "pariwisata hospitality hotel tour travel guide tourism wisata perhotelan",
    "traveling": "pariwisata hospitality hotel tour travel guide tourism wisata perhotelan",
    "pariwisata": "pariwisata hospitality hotel tour travel guide tourism wisata perhotelan",
    "masak": "food beverage tata boga kitchen pastry kuliner makanan minuman chef",
    "memasak": "food beverage tata boga kitchen pastry kuliner makanan minuman chef",
    "kuliner": "food beverage tata boga kitchen pastry kuliner makanan minuman chef",
    "desain": "desain visual kreatif grafis komunikasi media digital",
    "komunikasi": "komunikasi media jurnalistik broadcast public relations PR",
    "film": "film broadcasting multimedia produksi sinema animasi video",
    "musik": "musik audio sound production recording entertainment",
    "olahraga": "sport fitness kesehatan health wellness management",
    "data": "data science analytics statistika machine learning artificial intelligence AI",
    "game": "game development interactive design programming unity multimedia",
}

@st.cache_data
def load_data():
    df = pd.read_csv('List Mata Kuliah UBM.xlsx - Sheet1.csv')
    df = df.dropna()
    df['combined_features'] = df['Course'].astype(str) + ' ' + df['Program'].astype(str)
    return df

def detect_chatbot_responses(user_input):
    user_input_lower = user_input.lower()
    responses_shown = []
    
    if "tidur" in user_input_lower or "rebahan" in user_input_lower or "malas" in user_input_lower:
        st.info("😴 Wah, butuh istirahat ya? Sayangnya belum ada jurusan 'Tidur', tapi coba cek matkul santai ini...")
        responses_shown.append("relax")
    
    if "duit" in user_input_lower or "uang" in user_input_lower or "kaya" in user_input_lower or "cuan" in user_input_lower:
        st.success("💰 Orientasi masa depan mantap! Cek mata kuliah bisnis ini biar makin cuan.")
        responses_shown.append("money")
    
    if "game" in user_input_lower or "gaming" in user_input_lower:
        st.success("🎮 Daripada cuma main, mending bikin gamenya di jurusan ini!")
        responses_shown.append("game")
    
    if ("menggambar" in user_input_lower or "gambar" in user_input_lower or "seni" in user_input_lower or 
        "melukis" in user_input_lower or "desain" in user_input_lower) and "game" not in responses_shown:
        st.success("🎨 Kreativitas tanpa batas! Jurusan desain ini cocok buat kamu yang suka berkarya.")
        responses_shown.append("art")
    
    if "musik" in user_input_lower or "nyanyi" in user_input_lower or "band" in user_input_lower:
        st.info("🎵 Passion di musik? Cek mata kuliah ini untuk mengasah skill kamu!")
        responses_shown.append("music")
    
    if "olahraga" in user_input_lower or "sport" in user_input_lower or "fitness" in user_input_lower or "atlet" in user_input_lower:
        st.success("⚽ Sehat itu penting! Lihat mata kuliah yang cocok untuk kamu yang aktif.")
        responses_shown.append("sports")
    
    if ("komunikasi" in user_input_lower or "presenter" in user_input_lower or "mc" in user_input_lower or 
        "public speaking" in user_input_lower) and "game" not in responses_shown:
        st.success("🎤 Jago ngomong? Perfect! Ini mata kuliah untuk kamu yang suka berkomunikasi.")
        responses_shown.append("communication")
    
    if "masak" in user_input_lower or "memasak" in user_input_lower or "kuliner" in user_input_lower or "chef" in user_input_lower:
        st.success("👨‍🍳 MasterChef vibes! Cek mata kuliah kuliner dan hospitality ini.")
        responses_shown.append("culinary")
    
    if ("jalan" in user_input_lower and "jalan" in user_input_lower) or "traveling" in user_input_lower or "wisata" in user_input_lower or "tour" in user_input_lower:
        st.success("✈️ Hobi jalan-jalan? Ini mata kuliah pariwisata yang cocok buat kamu!")
        responses_shown.append("travel")
    
    if ("akuntansi" in user_input_lower or "akuntan" in user_input_lower) and "money" not in responses_shown:
        st.info("📊 Teliti sama angka? Akuntansi bisa jadi pilihan karir cemerlang!")
        responses_shown.append("accounting")
    
    if "bahasa" in user_input_lower or "english" in user_input_lower or "mandarin" in user_input_lower or "translator" in user_input_lower:
        st.success("🗣️ Multilingual skill itu valuable! Lihat program bahasa yang tersedia.")
        responses_shown.append("language")
    
    if "data" in user_input_lower or "analytics" in user_input_lower or "ai" in user_input_lower or "machine learning" in user_input_lower:
        st.success("📈 Data is the new oil! Cek jurusan Data Science dan AI ini.")
        responses_shown.append("data")
    
    if "film" in user_input_lower or "video" in user_input_lower or "sinematografi" in user_input_lower or "youtuber" in user_input_lower:
        st.success("🎬 Content creator masa depan! Ini mata kuliah media dan film untuk kamu.")
        responses_shown.append("film")
    
    return len(responses_shown) > 0

def process_negation(user_input):
    negation_patterns = [
        r'\b(tidak\s+suka|gak\s+suka|ga\s+suka)\s+(\w+)',
        r'\b(benci)\s+(\w+)',
        r'\b(anti)\s+(\w+)',
    ]
    
    words_to_remove = []
    cleaned_text = user_input.lower()
    
    for pattern in negation_patterns:
        matches = re.finditer(pattern, cleaned_text)
        for match in matches:
            if len(match.groups()) >= 2:
                negated_word = match.group(len(match.groups()))
                words_to_remove.append(negated_word)
                cleaned_text = cleaned_text.replace(match.group(0), '')
    
    if words_to_remove:
        st.warning(f"⚠️ Sistem mendeteksi kata yang tidak disukai: {', '.join(words_to_remove)}. Mata kuliah terkait akan dihindari.")
    
    return cleaned_text, words_to_remove

def analyze_sentiment(user_input):
    try:
        blob = TextBlob(user_input)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        if polarity > 0.5:
            st.success("😊 Wow, semangat banget! Energi positif kamu keren! Mari kita cari mata kuliah yang pas.")
        elif polarity > 0.1:
            st.info("🙂 Terlihat antusias! Yuk kita cari rekomendasi terbaik untuk kamu.")
        elif polarity < -0.1:
            st.info("🤔 Kayaknya masih bingung ya? Tenang, sistem ini akan bantu kamu menemukan arah yang tepat!")
        
        if subjectivity > 0.7:
            st.caption("💭 Tips: Semakin spesifik minat kamu, semakin akurat rekomendasinya!")
        
        return {
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment': 'positive' if polarity > 0.1 else ('negative' if polarity < -0.1 else 'neutral')
        }
    except:
        return {'polarity': 0, 'subjectivity': 0, 'sentiment': 'neutral'}

def expand_query(user_query):
    expanded_query = user_query.lower()
    
    for keyword, expansion in KEYWORD_MAPPING.items():
        if keyword in expanded_query:
            expanded_query += ' ' + expansion
    
    return expanded_query

def get_recommendations(user_query, df_filtered, words_to_remove=None, top_n=10):
    if not user_query.strip():
        return pd.DataFrame()
    
    if df_filtered.empty:
        return pd.DataFrame()
    
    if words_to_remove:
        for word in words_to_remove:
            df_filtered = df_filtered[~df_filtered['combined_features'].str.lower().str.contains(word, na=False)]
    
    if df_filtered.empty:
        return pd.DataFrame()
    
    expanded_query = expand_query(user_query)
    
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf_vectorizer.fit_transform(df_filtered['combined_features'])
    query_vec = tfidf_vectorizer.transform([expanded_query])
    
    cosine_similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    df_results = df_filtered.copy()
    df_results['Similarity Score'] = cosine_similarities
    
    df_results = df_results[df_results['Similarity Score'] > 0]
    df_results = df_results.sort_values('Similarity Score', ascending=False).head(top_n)
    df_results['Similarity Score'] = (df_results['Similarity Score'] * 100).round(2)
    
    return df_results[['Program', 'Semester', 'Course', 'Similarity Score']]

def recommend_career_paths(courses_list):
    if not courses_list:
        return []
    
    career_mapping = {
        'Informatika': ['Software Engineer', 'Full Stack Developer', 'DevOps Engineer', 'System Analyst', 'IT Consultant'],
        'Data Science': ['Data Scientist', 'Data Analyst', 'Machine Learning Engineer', 'Business Intelligence Analyst', 'AI Researcher'],
        'Desain Komunikasi Visual': ['Graphic Designer', 'UI/UX Designer', 'Art Director', 'Brand Designer', 'Creative Director'],
        'Desain Interaktif': ['UX Designer', 'Game Designer', 'Motion Graphics Designer', 'Interactive Media Designer', 'Web Designer'],
        'Manajemen': ['Business Manager', 'Project Manager', 'Marketing Manager', 'HR Manager', 'Entrepreneur'],
        'Akuntansi': ['Accountant', 'Tax Consultant', 'Financial Analyst', 'Auditor', 'Finance Manager'],
        'Sistem Informasi': ['System Analyst', 'Business Analyst', 'IT Project Manager', 'ERP Consultant', 'Database Administrator'],
        'Bahasa Inggris': ['Translator', 'Teacher', 'Content Writer', 'Editor', 'International Relations Specialist'],
        'Bahasa Mandarin': ['Mandarin Translator', 'Language Teacher', 'International Business Specialist', 'Tour Guide'],
        'Bisnis Digital': ['Digital Marketing Specialist', 'E-commerce Manager', 'Social Media Manager', 'Digital Strategist', 'Growth Hacker'],
        'Hospitality dan Pariwisata': ['Hotel Manager', 'Event Planner', 'Tour Guide', 'Travel Consultant', 'F&B Manager'],
        'Ilmu Komunikasi': ['Public Relations Specialist', 'Journalist', 'Content Creator', 'Social Media Manager', 'Communications Manager']
    }
    
    course_keywords_mapping = {
        'programming|algoritma|web|mobile|software': ['Software Developer', 'Programmer', 'Web Developer'],
        'data|analytics|machine learning|ai|artificial': ['Data Scientist', 'Data Analyst', 'ML Engineer'],
        'desain|design|visual|grafis|ui|ux': ['Designer', 'UI/UX Designer', 'Graphic Designer'],
        'game|gaming|interactive': ['Game Developer', 'Game Designer'],
        'bisnis|business|manajemen|marketing': ['Business Analyst', 'Marketing Specialist', 'Manager'],
        'akuntansi|accounting|finance|keuangan': ['Accountant', 'Financial Analyst'],
        'komunikasi|media|jurnalis|public': ['Communications Specialist', 'Media Specialist', 'Journalist'],
        'hospitality|pariwisata|tourism|hotel': ['Tourism Professional', 'Hotel Manager']
    }
    
    programs = [course['Program'] for course in courses_list]
    course_names = ' '.join([course['Course'].lower() for course in courses_list])
    
    recommended_careers = set()
    
    for program in programs:
        for key, value in career_mapping.items():
            if key in program:
                recommended_careers.update(value[:3])
    
    for pattern, careers in course_keywords_mapping.items():
        if re.search(pattern, course_names):
            recommended_careers.update(careers)
    
    return list(recommended_careers)[:8]

def main():
    st.set_page_config(
        page_title="Rekomendasi Mata Kuliah UBM",
        page_icon="🎓",
        layout="wide"
    )
    
    if 'bookmarks' not in st.session_state:
        st.session_state.bookmarks = []
    
    st.title("🎓 Sistem Rekomendasi Mata Kuliah UBM dengan Chatbot")
    st.markdown("---")
    
    df = load_data()
    
    st.sidebar.header("🔍 Filter Pencarian")
    st.sidebar.markdown("Pilih jurusan dan semester untuk mempersempit hasil rekomendasi")
    
    program_list = ["Semua Jurusan"] + sorted(df['Program'].unique().tolist())
    selected_program = st.sidebar.selectbox(
        "📚 Pilih Jurusan:",
        options=program_list,
        help="Pilih jurusan yang ingin Anda lihat mata kuliahnya"
    )
    
    semester_list = ["Semua Semester"] + sorted(df['Semester'].unique().tolist())
    selected_semester = st.sidebar.selectbox(
        "📅 Pilih Semester:",
        options=semester_list,
        help="Pilih semester yang ingin Anda lihat mata kuliahnya"
    )
    
    st.sidebar.markdown("---")
    
    st.sidebar.header("⭐ Mata Kuliah Favorit")
    if st.session_state.bookmarks:
        st.sidebar.success(f"📌 {len(st.session_state.bookmarks)} mata kuliah tersimpan")
        
        for idx, bookmark in enumerate(st.session_state.bookmarks):
            with st.sidebar.expander(f"📚 {bookmark['Course'][:30]}..."):
                st.write(f"**Program:** {bookmark['Program']}")
                st.write(f"**Semester:** {bookmark['Semester']}")
                st.write(f"**Mata Kuliah:** {bookmark['Course']}")
                if st.button(f"🗑️ Hapus", key=f"remove_{idx}"):
                    st.session_state.bookmarks.pop(idx)
                    st.rerun()
        
        col_del, col_exp = st.sidebar.columns(2)
        with col_del:
            if st.button("🗑️ Hapus Semua", use_container_width=True, key="delete_all"):
                st.session_state.bookmarks = []
                st.rerun()
        with col_exp:
            bookmarks_df = pd.DataFrame(st.session_state.bookmarks)
            csv_bookmarks = bookmarks_df.to_csv(index=False)
            st.download_button(
                label="📥 Export CSV",
                data=csv_bookmarks,
                file_name="bookmark_mata_kuliah.csv",
                mime="text/csv",
                use_container_width=True,
                key="export_bookmarks"
            )
        
        st.sidebar.markdown("---")
        
        st.sidebar.header("💼 Rekomendasi Jalur Karir")
        career_paths = recommend_career_paths(st.session_state.bookmarks)
        
        if career_paths:
            st.sidebar.success(f"Berdasarkan {len(st.session_state.bookmarks)} mata kuliah favorit kamu, berikut karir yang cocok:")
            for career in career_paths:
                st.sidebar.write(f"✨ {career}")
        else:
            st.sidebar.info("Bookmark lebih banyak mata kuliah untuk mendapatkan rekomendasi karir!")
    else:
        st.sidebar.info("Belum ada mata kuliah yang di-bookmark")
    
    st.sidebar.markdown("---")
    
    df_filtered = df.copy()
    
    if selected_program != "Semua Jurusan":
        df_filtered = df_filtered[df_filtered['Program'] == selected_program]
    
    if selected_semester != "Semua Semester":
        df_filtered = df_filtered[df_filtered['Semester'] == selected_semester]
    
    st.sidebar.info(f"📊 **Total mata kuliah tersedia:** {len(df_filtered)}")
    
    if df_filtered.empty:
        st.error("⚠️ Data tidak ditemukan untuk kombinasi jurusan dan semester yang dipilih. Silakan ubah filter Anda.")
        return
    
    st.markdown("""
    ### 💡 Cara Menggunakan:
    1. **Pilih Filter** di sidebar (jurusan & semester) - opsional
    2. **Ketik minat atau hobi** kamu dengan bahasa santai
    3. Sistem chatbot akan merespon input khusus dengan pesan lucu
    4. **Sentiment analysis** akan memahami emosi dan konteks kamu
    5. Sistem akan **menghindari** mata kuliah yang tidak kamu sukai (gunakan "tidak suka", "benci", "gak suka", "anti")
    6. Semakin tinggi skor, semakin cocok mata kuliah tersebut!
    
    **Contoh:** 
    - "Saya suka menggambar dan jalan-jalan"
    - "Saya tertarik bisnis dan uang"
    - "Saya suka game tapi tidak suka menghitung"
    - "Saya suka ngoding tapi benci matematika"
    """)
    
    user_input = st.text_area(
        "✍️ Masukkan minat atau hobi kamu:",
        placeholder="Contoh: Saya suka game tapi tidak suka menghitung...",
        help="Gunakan bahasa santai! Sistem memahami 'tidur', 'duit', 'game', dan kata negatif seperti 'tidak suka', 'benci'",
        height=100
    )
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        search_button = st.button("🔍 Cari Rekomendasi", type="primary", use_container_width=True)
    
    if search_button and user_input:
        with st.spinner("🔄 Mencari mata kuliah yang cocok untuk kamu..."):
            chatbot_triggered = detect_chatbot_responses(user_input)
            
            sentiment_info = analyze_sentiment(user_input)
            
            cleaned_input, words_to_remove = process_negation(user_input)
            
            recommendations = get_recommendations(cleaned_input, df_filtered, words_to_remove, top_n=10)
            
            if not recommendations.empty:
                st.success(f"✅ Ditemukan **{len(recommendations)} mata kuliah** yang cocok dengan minat kamu!")
                
                st.markdown("### 📚 Rekomendasi Mata Kuliah:")
                
                for enum_idx, (df_idx, row) in enumerate(recommendations.iterrows()):
                    col_course, col_bookmark = st.columns([5, 1])
                    
                    with col_course:
                        st.markdown(f"**{row['Course']}**")
                        st.caption(f"📚 {row['Program']} | 📅 Semester {row['Semester']} | 📊 Skor: {row['Similarity Score']}%")
                    
                    with col_bookmark:
                        bookmark_exists = any(
                            b['Course'] == row['Course'] and 
                            b['Program'] == row['Program'] and 
                            b['Semester'] == row['Semester'] 
                            for b in st.session_state.bookmarks
                        )
                        
                        if not bookmark_exists:
                            if st.button("⭐ Simpan", key=f"btn_save_{enum_idx}", type="secondary"):
                                bookmark_data = {
                                    'Program': row['Program'],
                                    'Semester': row['Semester'],
                                    'Course': row['Course'],
                                    'Similarity Score': row['Similarity Score']
                                }
                                st.session_state.bookmarks.append(bookmark_data)
                                st.rerun()
                        else:
                            st.button("✅ Tersimpan", key=f"btn_saved_{enum_idx}", disabled=True, type="secondary")
                    
                    st.markdown("---")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Total Rekomendasi", len(recommendations))
                with col_b:
                    avg_score = recommendations['Similarity Score'].mean()
                    st.metric("Rata-rata Skor", f"{avg_score:.2f}%")
                
                csv_data = recommendations.to_csv(index=False)
                st.download_button(
                    label="📥 Download Rekomendasi (CSV)",
                    data=csv_data,
                    file_name="rekomendasi_mata_kuliah.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                st.info(f"💡 **Tips:** Skor menunjukkan tingkat kesesuaian mata kuliah dengan minat kamu. Semakin tinggi skor (mendekati 100%), semakin cocok!")
                
            else:
                st.warning("❌ Tidak ditemukan mata kuliah yang cocok dengan kata kunci Anda. Coba gunakan kata kunci yang berbeda atau ubah filter!")
    
    elif search_button and not user_input:
        st.warning("⚠️ Silakan masukkan minat atau hobi kamu terlebih dahulu!")
    
    st.markdown("---")
    
    col_exp1, col_exp2 = st.columns(2)
    
    with col_exp1:
        with st.expander("📖 Kata Kunci yang Dipahami Sistem"):
            st.markdown("""
            **Kata Kunci Positif:**
            - **Kreatif/Seni:** menggambar, gambar, seni, desain
            - **Bisnis:** jualan, dagang, bisnis
            - **Teknologi:** ngoding, coding, komputer
            - **Keuangan:** hitung, angka, uang, duit, kaya
            - **Pariwisata:** jalan-jalan, traveling, pariwisata
            - **Kuliner:** masak, memasak, kuliner
            - **Media:** komunikasi, film, musik
            - **Data:** data, analytics, machine learning
            - **Game:** game, gaming
            
            **Kata Kunci Negatif (untuk menghindari):**
            - tidak suka, gak suka, ga suka
            - benci
            - anti
            """)
    
    with col_exp2:
        with st.expander("ℹ️ Tentang Sistem"):
            st.markdown(f"""
            **Sistem Rekomendasi Mata Kuliah UBM**
            
            - 📊 Total Database: **{len(df)} mata kuliah**
            - 🎯 Algoritma: **TF-IDF + Cosine Similarity**
            - 🧠 Smart Search: **Keyword Expansion**
            - 🤖 Chatbot: **Interactive Responses**
            - 💭 Sentiment Analysis: **Context Understanding**
            - 🚫 Negation Handling: **Avoid Unwanted Courses**
            - 🎓 Program Studi: **{len(df['Program'].unique())} jurusan**
            - 📅 Semester: **1 - 8**
            
            Sistem ini menggunakan AI untuk menemukan mata kuliah yang paling sesuai dengan minat dan hobi Anda, dengan memahami emosi dan konteks kamu, sambil menghindari topik yang tidak Anda sukai!
            """)

if __name__ == "__main__":
    main()
