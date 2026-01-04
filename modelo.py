import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle

class SistemaRecomendacao:
    """Sistema de Recomendação de Filmes baseado em Filtro Colaborativo"""
    
    def __init__(self):
        self.movies = None
        self.ratings = None
        self.matriz_avaliacoes = None
        self.similaridade_usuarios = None

    def carregar_dados(self, caminho_movies='dataset/movies.csv', caminho_ratings='dataset/ratings.csv'):
        """Carrega os datasets de filmes e avaliações"""
        print("📂 Carregando dados...")
        self.movies = pd.read_csv(caminho_movies)
        self.ratings = pd.read_csv(caminho_ratings)
        print(f"✅ {len(self.movies)} filmes e {len(self.ratings)} avaliações carregados!")
        
    def criar_matriz(self):
        """Cria matriz usuário-filme"""
        print("\n🔨 Criando matriz usuário-filme...")
        self.matriz_avaliacoes = self.ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        print(f"✅ Matriz criada: {self.matriz_avaliacoes.shape[0]} usuários × {self.matriz_avaliacoes.shape[1]} filmes")
        
    def calcular_similaridade(self):
        """Calcula similaridade entre usuários usando cosseno"""
        print("\n🧮 Calculando similaridade entre usuários...")
        similaridade = cosine_similarity(self.matriz_avaliacoes)
        self.similaridade_usuarios = pd.DataFrame(
            similaridade,
            index=self.matriz_avaliacoes.index,
            columns=self.matriz_avaliacoes.index
        )
        print("✅ Similaridade calculada!")
        
    def treinar(self):
        """Pipeline completo de treinamento"""
        print("\n" + "="*60)
        print("🚀 INICIANDO TREINAMENTO DO MODELO")
        print("="*60)
        
        self.carregar_dados()
        self.criar_matriz()
        self.calcular_similaridade()
        
        print("\n" + "="*60)
        print("✅ MODELO TREINADO COM SUCESSO!")
        print("="*60)
        
    def recomendar(self, user_id, n_recomendacoes=10, n_usuarios_similares=10):
        """
        Recomenda filmes para um usuário baseado em usuários similares
        
        Args:
            user_id: ID do usuário
            n_recomendacoes: Número de filmes a recomendar
            n_usuarios_similares: Número de usuários similares a considerar
        """
        # Verificar se usuário existe
        if user_id not in self.matriz_avaliacoes.index:
            return None, f"❌ Usuário {user_id} não encontrado no sistema!"
        
        # Encontrar usuários similares (excluindo o próprio usuário)
        usuarios_similares = self.similaridade_usuarios[user_id].sort_values(
            ascending=False
        )[1:n_usuarios_similares+1]
        
        # Filmes já vistos pelo usuário
        filmes_usuario = self.matriz_avaliacoes.loc[user_id]
        filmes_vistos = filmes_usuario[filmes_usuario > 0].index.tolist()
        
        # Calcular previsões para filmes não vistos
        recomendacoes = {}
        
        for movie_id in self.matriz_avaliacoes.columns:
            if movie_id not in filmes_vistos:
                # Coletar avaliações de usuários similares para este filme
                notas_similares = []
                pesos = []
                
                for similar_user_id in usuarios_similares.index:
                    nota = self.matriz_avaliacoes.loc[similar_user_id, movie_id]
                    if nota > 0:  # Usuário similar avaliou este filme
                        notas_similares.append(nota)
                        pesos.append(usuarios_similares[similar_user_id])
                
                # Se pelo menos um usuário similar avaliou, calcular média ponderada
                if notas_similares:
                    nota_prevista = np.average(notas_similares, weights=pesos)
                    recomendacoes[movie_id] = nota_prevista
        
        # Ordenar e pegar top N
        top_filmes = sorted(recomendacoes.items(), key=lambda x: x[1], reverse=True)[:n_recomendacoes]
        
        # Buscar informações dos filmes
        resultados = []
        for movie_id, nota in top_filmes:
            filme_info = self.movies[self.movies['movieId'] == movie_id]
            if not filme_info.empty:
                titulo = filme_info.iloc[0]['title']
                generos = filme_info.iloc[0]['genres']
                resultados.append({
                    'titulo': titulo,
                    'nota_prevista': nota,
                    'generos': generos,
                    'movie_id': movie_id
                })
        
        return resultados, None
    
    def obter_filmes_vistos(self, user_id, n=10):
        """Retorna os filmes que o usuário já assistiu"""
        if user_id not in self.ratings['userId'].values:
            return None
        
        filmes_usuario = self.ratings[self.ratings['userId'] == user_id].merge(
            self.movies, on='movieId'
        ).sort_values('rating', ascending=False).head(n)
        
        resultados = []
        for _, row in filmes_usuario.iterrows():
            resultados.append({
                'titulo': row['title'],
                'nota': row['rating'],
                'generos': row['genres']
            })
        
        return resultados
    
    def estatisticas(self):
        """Retorna estatísticas do sistema"""
        stats = {
            'total_filmes': len(self.movies),
            'total_avaliacoes': len(self.ratings),
            'total_usuarios': self.ratings['userId'].nunique(),
            'nota_media': self.ratings['rating'].mean(),
            'avaliacoes_por_usuario': self.ratings.groupby('userId').size().mean()
        }
        return stats
    
    def salvar_modelo(self, caminho='modelo_treinado.pkl'):
        """Salva o modelo treinado"""
        with open(caminho, 'wb') as f:
            pickle.dump(self, f)
        print(f"💾 Modelo salvo em: {caminho}")
    
    @staticmethod
    def carregar_modelo(caminho='modelo_treinado.pkl'):
        """Carrega um modelo treinado"""
        with open(caminho, 'rb') as f:
            modelo = pickle.load(f)
        print(f"📂 Modelo carregado de: {caminho}")
        return modelo


# Teste rápido do modelo
if __name__ == "__main__":
    # Criar e treinar modelo
    sistema = SistemaRecomendacao()
    sistema.treinar()
    
    # Estatísticas
    stats = sistema.estatisticas()
    print("\n" + "="*60)
    print("📊 ESTATÍSTICAS DO SISTEMA")
    print("="*60)
    print(f"🎬 Total de filmes: {stats['total_filmes']:,}")
    print(f"⭐ Total de avaliações: {stats['total_avaliacoes']:,}")
    print(f"👥 Total de usuários: {stats['total_usuarios']:,}")
    print(f"📈 Nota média: {stats['nota_media']:.2f}")
    print(f"📊 Avaliações por usuário: {stats['avaliacoes_por_usuario']:.1f}")
    
    # Testar recomendações para usuário 1
    usuario_teste = 1
    print("\n" + "="*60)
    print(f"🎯 TESTANDO RECOMENDAÇÕES PARA USUÁRIO {usuario_teste}")
    print("="*60)
    
    # Filmes já vistos
    print(f"\n📽️  Filmes assistidos pelo usuário {usuario_teste}:")
    filmes_vistos = sistema.obter_filmes_vistos(usuario_teste, n=5)
    if filmes_vistos:
        for i, filme in enumerate(filmes_vistos, 1):
            print(f"{i}. {filme['titulo'][:50]:<50} ⭐ {filme['nota']:.1f}")
    
    # Recomendações
    print(f"\n✨ Top 10 recomendações para usuário {usuario_teste}:")
    recomendacoes, erro = sistema.recomendar(usuario_teste, n_recomendacoes=10)
    
    if erro:
        print(erro)
    else:
        for i, rec in enumerate(recomendacoes, 1):
            print(f"{i:2d}. {rec['titulo'][:45]:<45} ⭐ {rec['nota_prevista']:.2f} | {rec['generos']}")
    
    # Salvar modelo
    sistema.salvar_modelo()