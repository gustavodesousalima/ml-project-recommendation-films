import streamlit as st
import pandas as pd
from modelo import SistemaRecomendacao
import os

# Configuração da página
st.set_page_config(
    page_title="Sistema de Recomendação de Filmes",
    page_icon="🎬",
    layout="wide"
)

# Estilo CSS customizado
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
    }
    .filme-card {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Título
st.title("🎬 Sistema de Recomendação de Filmes")
st.markdown("---")

# Cache do modelo para não recarregar toda vez
@st.cache_resource
def carregar_sistema():
    """Carrega ou treina o sistema de recomendação"""
    if os.path.exists('modelo_treinado.pkl'):
        sistema = SistemaRecomendacao.carregar_modelo()
    else:
        sistema = SistemaRecomendacao()
        sistema.treinar()
        sistema.salvar_modelo()
    return sistema

# Carregar sistema
with st.spinner('Carregando sistema de recomendação...'):
    sistema = carregar_sistema()

st.success('✅ Sistema carregado com sucesso!')

# Mostrar estatísticas
stats = sistema.estatisticas()
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🎬 Filmes", f"{stats['total_filmes']:,}")
with col2:
    st.metric("⭐ Avaliações", f"{stats['total_avaliacoes']:,}")
with col3:
    st.metric("👥 Usuários", f"{stats['total_usuarios']:,}")
with col4:
    st.metric("📈 Nota Média", f"{stats['nota_media']:.2f}")

st.markdown("---")

# Interface principal
col_esq, col_dir = st.columns([1, 2])

with col_esq:
    st.subheader("⚙️ Configurações")
    
    # Input do usuário
    user_id = st.number_input(
        "Digite seu ID de usuário:",
        min_value=1,
        max_value=stats['total_usuarios'],
        value=1,
        step=1
    )
    
    # Número de recomendações
    n_recomendacoes = st.slider(
        "Quantas recomendações você quer?",
        min_value=5,
        max_value=20,
        value=10
    )
    
    # Botão de recomendar
    recomendar_btn = st.button("🎯 Gerar Recomendações", type="primary")

with col_dir:
    st.subheader("📊 Resultados")
    
    if recomendar_btn:
        # Mostrar filmes já vistos
        with st.expander("📽️ Filmes que você já assistiu", expanded=False):
            filmes_vistos = sistema.obter_filmes_vistos(user_id, n=10)
            
            if filmes_vistos:
                for filme in filmes_vistos:
                    st.markdown(f"""
                        <div class="filme-card" style="color: #222;">
                            <strong>{filme['titulo']}</strong><br>
                            ⭐ Sua nota: {filme['nota']:.1f} | 
                            🎭 {filme['generos']}
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("Você ainda não avaliou nenhum filme!")
        
        # Gerar recomendações
        st.markdown("### ✨ Suas Recomendações Personalizadas")
        
        with st.spinner('Calculando recomendações...'):
            recomendacoes, erro = sistema.recomendar(user_id, n_recomendacoes=n_recomendacoes)
        
        if erro:
            st.error(erro)
        elif recomendacoes:
            # Criar tabs para diferentes visualizações
            tab1, tab2 = st.tabs(["📋 Lista", "📊 Tabela"])
            
            with tab1:
                for i, rec in enumerate(recomendacoes, 1):
                    # Criar card para cada filme
                    with st.container():
                        col_num, col_info = st.columns([0.5, 9.5])
                        
                        with col_num:
                            st.markdown(f"### {i}")
                        
                        with col_info:
                            st.markdown(f"**{rec['titulo']}**")
                            st.caption(f"⭐ Nota prevista: {rec['nota_prevista']:.2f} | 🎭 {rec['generos']}")
                        
                        st.markdown("---")
            
            with tab2:
                # Criar DataFrame para visualização em tabela
                df_rec = pd.DataFrame(recomendacoes)
                df_rec.index = range(1, len(df_rec) + 1)
                df_rec['nota_prevista'] = df_rec['nota_prevista'].round(2)
                
                st.dataframe(
                    df_rec[['titulo', 'nota_prevista', 'generos']],
                    use_container_width=True,
                    column_config={
                        "titulo": "Filme",
                        "nota_prevista": st.column_config.NumberColumn(
                            "Nota Prevista",
                            format="⭐ %.2f"
                        ),
                        "generos": "Gêneros"
                    }
                )
        else:
            st.info("Não foi possível gerar recomendações para este usuário.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>💡 Dica: Experimente diferentes IDs de usuário para ver recomendações variadas!</p>
        <p>Sistema baseado em Filtro Colaborativo com Similaridade de Cosseno</p>
    </div>
""", unsafe_allow_html=True)