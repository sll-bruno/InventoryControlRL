import numpy as np

class LinearApprox:
    def __init__(self, env, learning_rate=0.01):
        self.env = env
        self.alpha = learning_rate
        self.C_max = env.C_max
        
        # Definição do tamanho do vetor de features:
        # 1 (Bias) + 3 (v, i, v*i) + 2 (v^2, i^2) + 7 (Dias da semana one-hot) = 13 features
        self.n_features = 13
        self.n_actions = env.C_max + 1
        
        # Matriz de pesos: Uma linha de pesos para cada ação possível
        # Inicializamos com valores pequenos aleatórios ou zeros
        self.weights = np.zeros((self.n_actions, self.n_features))

    def get_features(self, state):
        v, i, d = state
        
        # 1. Normalização (Crucial para Gradiente Descendente funcionar bem)
        v_norm = v / self.C_max
        i_norm = i / self.C_max
        
        # 2. One-Hot Encoding do Dia
        day_encoding = np.zeros(7)
        day_encoding[d] = 1.0
        
        # 3. Montagem do Vetor de Features
        features = np.array([
            1.0,                # Bias
            v_norm,             # Estoque linear
            i_norm,             # Transito linear
            v_norm * i_norm,    # INTERAÇÃO (Captura a diagonal do heatmap)
            v_norm**2,          # Estoque quadrático (custo de armazém cresce)
            i_norm**2           # Transito quadrático
        ])
        
        # Concatena tudo
        return np.concatenate((features, day_encoding))

    def predict(self, state, action=None):
        features = self.get_features(state)
        
        if action is not None:
            # Retorna Q(s,a) específico: produto escalar w_a * features
            return np.dot(self.weights[action], features)
        else:
            # Retorna Q(s, :) para todas as ações
            # Multiplicação de matriz: (n_actions x n_features) . (n_features)
            return np.dot(self.weights, features)

    def update(self, state, action, target):
        # Semi-Gradient SARSA update
        # w <- w + alpha * (Target - Prediction) * gradient
        # O gradiente de uma função linear w*x em relação a w é apenas x.
        
        prediction = self.predict(state, action)
        error = target - prediction
        features = self.get_features(state)
        
        # Atualiza apenas os pesos da ação escolhida
        self.weights[action] += self.alpha * error * features