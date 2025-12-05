import numpy as np

class InventoryEnv:

    def __init__(self, deterministic = False):

        self.C_max = 20
        self.max_days = 30 # Duração de um episódio

        self.unit_price = 10
        self.unit_cost = 4
        self.ship_cost = 2
        self.hold_cost = 1
        self.penalty_lost = 5

        self.action_space = list(range(self.C_max + 1))

        self.q = 0
        self.i = 0
        self.w = 0
        self.t = 0

        self.isDeterministic = deterministic

    def _get_demand(self):

        if self.W < 5:
            lambda_val = 2
        else:
            lambda_val = 4

        if self.isDeterministic:
            return lambda_val
        else:
            return np.random.poisson(lambda_val)

    def step(self, action):
        done = False
        
        self.Q = min(self.C_max, self.q + self.i)

        demand = self._get_demand()
        sold = min(self.q, demand)
        lost_sales = max(0, demand - self.Q)

        self.Q = max(0, self.Q - sold)

        receita = sold * self.unit_price

        if action > 0:
            order_cost = self.cost_fixed + (action * self.cost_unit)
        else:
            order_cost = 0

        holding_cost = self.Q * self.hold_cost
        penalty = lost_sales * self.penalty_lost
        reward = receita - order_cost - holding_cost - penalty

        ### Atualização de estado
        self.I = action
        self.w = (self.w + 1) % 7
        self.t += 1
        
        if self.t >= self.max_days:
            done = True
        else:
            done = False

        state = (self.q, self.i, self.w)

        return state, reward, done

    def reset(self):
        """
        Reinicia o ambiente para o início de um novo episódio e retorna o estado inicial (Q,I,W)
        """

        self.q = 5 # Começa com algum estoque
        self.i = 0
        self.w = 0
        self.t = 0

        return (self.q,self.i, self.w)