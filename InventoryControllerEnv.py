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

        self.v = 0
        self.i = 0
        self.d = 0
        self.t = 0
        self.last_demand = 0

        self.isDeterministic = deterministic

    def _get_demand(self):

        if self.d < 5:
            lambda_val = 3
        else:
            lambda_val = 6

        if self.isDeterministic:
            return lambda_val
        else:
            return np.random.poisson(lambda_val)

    def step(self, action):
        done = False

        self.v = min(self.C_max, self.v + self.i)

        demand = self._get_demand()
        self.last_demand = demand
        sold = min(self.v, demand)
        lost_sales = max(0, demand - self.v)

        self.v = max(0, self.v - sold)

        receita = sold * self.unit_price

        if action > 0:
            order_cost = self.ship_cost + (action * self.unit_cost)
        else:
            order_cost = 0

        holding_cost = self.v * self.hold_cost
        penalty = lost_sales * self.penalty_lost
        reward = receita - order_cost - holding_cost - penalty

        ### Atualização de estado
        self.i = action
        self.d = (self.d + 1) % 7
        self.t += 1
        
        if self.t >= self.max_days:
            done = True
        else:
            done = False

        state = (self.v, self.i, self.d)

        return state, reward, done

    def reset(self):
        """
        Reinicia o ambiente para o início de um novo episódio e retorna o estado inicial (V,I,D)
        """

        self.v = np.random.choice(range( (self.C_max + 1)//2 ))  
        self.i = np.random.choice(range( (self.C_max + 1)//2))  
        self.d = np.random.choice(range(7))
        self.t = 0
        self.last_demand = 0

        return (self.v,self.i, self.d)