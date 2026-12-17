import numpy as np


class EpsilonGreedy:
    """
    Clase base para estrategias epsilon-greedy, que nos permite en cada paso decidir entre explorar para aprender o explotar lo conocido
    Esta clase controla los valores de epsilon, y la estrategia de descenso que tenga. Además da los pasos en el mismo.
    Tambien, con el valor de epsiolon que tiene, sortea la accion entre explorar y explotar
    """

    def __init__(self,epsilon_max: float,epsilon_min: float,total_episodes: int,percentage_target: float,rng: np.random.Generator,):
        """
        El iniciciador guarda todos los hiperparametros que nosotros le pasamos, los que estan en el .yaml, a atributos de la clase

        :param epsilon_max: Es el maximo epsilo, por donde comenzamos
        :param epsilon_min: Es el epsilon minimo, en llegar ahi, se corta, y nos quedamos con ese epsilon hasta
        :param total_episodes: que se realicen todos los episodios de este parametro
        :param percentage_target: El numero de episodios donde queremos que epsilon este disminuyendo, en porcentage
        :param rng: La semilla de numpy
        """
        self.epsilon_max = float(epsilon_max)
        self.epsilon_min = float(epsilon_min)
        self.total_episodes = int(total_episodes)
        self.percentage_target = float(percentage_target)
        self.epsilon = self.epsilon_max#Empieza en el epsilon max
        self.rng = rng if rng is not None else np.random.default_rng()

        # Número de episodios hasta alcanzar epsilon_min, basado en el porcentage que queremos que este disminuyendo y el numero de episodios del entreno
        self.target_episodes = max(1, int(self.total_episodes * self.percentage_target))

    def random_action(self) -> bool:
        """
        Devuelve True con probabilidad epsilon (explorar) y False en caso contrario (explotar).
        Para eso genera un numero random, CON LA SEMILLA QUE LE PASAMOS entre 0 y 1.
        Si es menor que epsilon pues da TRUE, y exploramos, si es mayor da FALSE y explotamos
        """
        return bool(self.rng.random() < self.epsilon)

    def step(self) -> None:
        """
        Vale el siguiente metodo es como en java los de las clases abstractas
        Se definen aqui para que las clases hijas beban de ellos y los implementen
        Step pues segun que estrategia de descenso de epsilon, tendra una implementacion y otra
        """
        raise NotImplementedError("Las subclases deben implementar el método step().")

    def reset(self) -> None:
        """Reinicia epsilon a su valor máximo inicial."""
        self.epsilon = self.epsilon_max


class EpsilonGreedyLinear(EpsilonGreedy):
    """
    Decaimiento lineal: epsilon_t = max(epsilon_min, epsilon_0 - delta * t).
    Lo que hacemos es darle la perdida a epsilon, siempre comprobando que no se caiga por debajo del minimo
    Hemos dicho que es lineal, osea que en cada paso desciende un delta, que sera 1 partido el numero de episodios donde epsilon va bajando
    Asi pues sabemos que es lineal y cuando llegue al minimo pues siempre seguira al minimo
    """

    def __init__(self, **kwargs):#Lee tal cual los argumentos como arriba
        super().__init__(**kwargs)
        self.delta = (self.epsilon_max - self.epsilon_min) / self.target_episodes

    def step(self) -> None: #Define el decaemiento lineal, igual para todos los episodios donde epsilon decae
        self.epsilon = max(self.epsilon_min, self.epsilon - self.delta)


class EpsilonGreedyGeom(EpsilonGreedy):
    """
    Lo mismo que la otra subclase, ahora con decaemiento geometrico
    Multiplica epsilon por un factor constante delta (0 < delta < 1) en cada episodio.
    Se calcula de la formula del decaimiento geometrico y se controla que no pase el mínimo
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        ratio = max(1e-12, self.epsilon_min / max(1e-12, self.epsilon_max))
        self.delta = ratio ** (1.0 / self.target_episodes)

    def step(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.delta)


def create_epsilon_greedy(config: dict, rng: np.random.Generator) -> EpsilonGreedy:
    """
    Construye la estrategia epsilon-greedy configurada en el archivo .yaml
    Lo lee y segunlos hiperparametros devuelve un decaimiento geometrico o lineal

    Entonces, la ultima funcion, que esta fuera de las clases se llama 1 vez, y crea la clase que toque.
    Después, en cada paso se llama a step, que saca una accion random entre explorar y explotar segun el epsilon que sea.
    Por último, en cada episodio se llama a step y entonces avanza el epsilon segun la clase que hayamos creado, por tipo de decaimiento
    """
    strategy = str(config["epsilon_strategy"]).lower()

    params = dict(
        epsilon_max=config["epsilon_max"],
        epsilon_min=config["epsilon_min"],
        total_episodes=config["total_episodes"],
        percentage_target=config["percentage_target"],
        rng=rng,
    )
    if strategy == "linear":
        return EpsilonGreedyLinear(**params)
    if strategy in ("geom", "geometric"):
        return EpsilonGreedyGeom(**params)
    raise ValueError(f"Estrategia epsilon_strategy desconocida: '{strategy}'. Usa 'linear' o 'geom'.")