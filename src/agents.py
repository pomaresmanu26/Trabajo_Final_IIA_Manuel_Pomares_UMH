import numpy as np

class RandomAgent:
    """
    Baseline aleatorio. Selecciona acciones uniformemente al azar sin actualizar ninguna tabla Q.
    Es lo que nos sirve para comparar nuestros modelos con algo totalemente al azar.
    La tabla Q, aqui no se actualiza, la probabilidad de elegir entre algo es uniforme e igual para todos.
    No se crea directamente la tabla Q, solo se elige la accion al azar
    """

    def __init__(self, n_actions: int, rng: np.random.Generator):
        """
        El iniciador de la clase que permitirá elegir aleatoriamente

        :param n_actions: El numero de acciones del entorno, basico para saber cuantas hay que elegir y hacerlo
        :param rng: La semilla con la que se crearan los numeros aleatorios, que determinaran la accion escogida.
        """
        self.n_actions = int(n_actions)#Numero de acciones posibles, pasadas a int por si acaso
        self.rng = rng#La semilla generadora

    def select_action(self, state_d: tuple[int, int], epsilon: float = 1.0) -> int:
        """
        Elige la accion al azar, y devuelve el numero con la accion que toca.
        Solo usa el propio self que ya esta definido, los parametros se mantienen por la mera estructura.
        Como luego vamos a llamar a una accion cualquiera haga esto, dejamos los parametros para que no de error
        """
        return int(self.rng.integers(0, self.n_actions))#Sortemos un numero, que luego será accion entre 0 y 3, y la pasamos como entero por si acaso

    """
    Las ultimas tres funciones no sirven de nada ya que no hay tabla q porque esto no aprende es full random
    Las dejamos por lo mismo que hemos comentado antes, mantener la misma forma en los 3 agentes.
    Devuelven por tanto, un pass, para que si son llamadas simplemente no hagan nada y pasen
    Hay que dejarlas, imaginate luego que guardamos el agente como uno cualquiera, sea del tipo que sea, en una variable.
    Pues si llega a ser un RandomAgent y le aplicamos una de las 3 funciones, todo se ira al garete, por eso de dejan
    """
    def update_q_table(self,state_d: tuple[int, int],action: int,next_state_d: tuple[int, int],reward: float,terminated: bool,) -> None:
        pass

    def save_q_table(self, filename: str) -> None:
        pass

    def read_q_table(self, filename: str) -> None:
        pass


class QLearning:
    """
    Es el segundo actor, la clase QLearning, un método off-olicy que va ajustando una tabla Q con lo que hay que hacer
    Este metodo basicamente actualiza la tabla Q, que es la de retornos esperados al realizar una accion a en un estado s
    La idea es maximizar ese retorno cogiendo en cada paso el paso que mejor venga, y actualizando las celdas muy importante, suponiendo que cogemos el mejor de los casos siempre
    Para actualizar una celda Q, el metodo Q-learning solo necesita al estado al que se ha llegado, y de el lee cual es la mejor Q esperada.
    Otros como sarsa tambien leen la accion a la que han llegado, osea la que se cogeria despues por politica, este no, por eso lo de que le da igual la politica
    La estructura es la misma que el agente random, pero aqui las acciones si se eligen (a veces) siguiendo una politica de dicha tabla Q

    Y digo a veces porque aqui ya entra el epsilon, a la hora de avanzar, es decir, de elegir una accion en el train, miramos epsilon
    Epsilon es la probabilidad de que el algoritmo explore al azar, como random agent o aplique lo aprendido de la tabla q
    Cada vez, epsilon se hará mas pequeño, aplicando mas veces lo aprendido, porque al final ya sabe mas, y con ello actualizando Q
    """

    def __init__(self,bins: tuple[int, int],n_actions: int,alpha: float,gamma: float,rng: np.random.Generator,):
        """
        Inicia la tabla Q, creandola vacia y a partir de los hiperparametros del entorno.
        No recibe los de epsilon, porque se calcula en su clase a parte, y directamente esta clase lee solo el valor que se calculo

        :param bins: Es el numero de estados, de ambas variables
        :param n_actions: El numero de acciones posibles
        :param alpha: La tasa de aprendizaje de Q
        :param gamma: El valor que se le da a las ultimos pasos
        :param rng: La semilla aleatoria
        """

        #Los guarda como atributos de la clase
        self.bins = tuple(int(b) for b in bins)
        self.n_actions = int(n_actions)
        self.learning_rate = float(alpha)
        self.discount_rate = float(gamma)
        self.rng = rng

        #Crea la tabla Q, la que va a ir actualizando en cada episodio, primero se crea vacia
        self.q_table = np.zeros((*self.bins, self.n_actions), dtype=np.float64)

    def select_action(self, state_d: tuple[int, int], epsilon: float) -> int:
        """
        Esta funcion selecciona la siguiente accion, explorar o explotar
        Antes de nada hay que entender que se eligira al azar entre ambas acciones, con probabilidad epsilon de explorar
        Epsilon se controla desde fuera, y como ya comentamos va bajando
        :param state_d: Es el estado actual donde nos encontramos, DISCRETIZADO, tupla de los estados en todas las variables
        :param epsilon: Es el epsilon que he comentado, probabilidad de explorar
        :return: La siguiente accion, sea al azar si explora o la mejor accion para el estado q, si explota
        """
        if self.rng.random() < epsilon:#Genera un numero random del 0 al 1, compara con epsilon que es la probabilidad
            return int(self.rng.integers(0, self.n_actions))  # Explorar, es decir, realiza una accion al azar
        return int(np.argmax(self.q_table[state_d])) # Explotar, es decir, realiza la accion con mayor Q esperado, devuelve el indice del Q mas alto en el estado d.

    def update_q_table(self,state_d: tuple[int, int],action: int,next_state_d: tuple[int, int],reward: float,terminated: bool,) -> None:
        """
        Es la funcion que actualiza la tabla Q, la que tiene los retornos estimados para cada estado y accion
        Para actualizar la tabla lo que necesita es saber el maximo valor del proximo estado.
        Recordemos que Q-learning actualiza la Q-table suponiendo que en el proximo estado cogera la mejor accion
        Por tanto si tiene el siguiente estado coge el maximo Q entre sus acciones y ese es el que usa para actualizar el Q del estado actual

        :param state_d: Es el estado actual, donde nos encontramos y donde aplicamos
        :param action: la accion action, que nos llevara
        :param next_state_d: al estado next_estate_d. Luego guardamos la
        :param reward: que esta acción nos reporto y tambien recibimos si el estado
        :param terminated: Es terminal y por tanto se acaba el episodio
        :return:
        """
        # Si terminated=True (llegó a la meta x >= 0.5), el valor futuro es 0.
        # Si no, como dijimos antes, cogemos la mejor accion posible, el mejor Q desde el proximo estado
        best_next_q = 0.0 if terminated else float(np.max(self.q_table[next_state_d]))

        """
        Vale luego para actualizar Q nosotros utilizamos la recompensa que nos ha dado la accion mas la recompensa esperada que nos queda
        Luego lo que queremos hacer es maximizar esa recompensa, por tanto actualizamos la Q actual con la mejor Q que se estima en el siguiente.
        Lo que hacemos es juntarlas, por eso utilizamos el target, que es la q a la que nos queremos parecer. La formula viene de la ecuacion de Bellman, y en Q-learning queda tal que así:
        
        Q_nueva = Q_actual + tasa_aprendizaje*[recompensa + gamma*max[Q_futuro] - Q_actual]
        
        Gamma y tasa_aprendizaje son hiperparametros. Luego lo demas viene de la recompensa que nos da la accion (en el entorno es siempre -1) y de la tabla Q
        Pues nada con todo eso aplicamos la formuloncia, y actualizamos nuestra tabla Q
        """
        td_target = reward + self.discount_rate * best_next_q
        td_error = td_target - self.q_table[state_d][action]
        self.q_table[state_d][action] += self.learning_rate * td_error

    def save_q_table(self, filename: str) -> None:
        """
        Facil, guarda la tabla Q en formato .npy, para luego poder leerla otra vez

        :param filename: El nombre del fichero
        """
        with open(filename, "wb") as f:
            np.save(f, self.q_table)

    def read_q_table(self, filename: str) -> None:
        """
        Carga una tabla Q entrenada desde disco (.npy) para evaluación separada.
        La usamos para una vez entrenada, usarla para evaluar en el conjunto test.
        """
        with open(filename, "rb") as f:
            self.q_table = np.load(f)


class DoubleQLearning:
    """Método 2 (para subir nota): Double Q-learning tabular (van Hasselt, 2010).

    Diferencia respecto a Q-learning visto en clase (Guía del proyecto, Apartado 5):
        Q-learning estándar usa la misma tabla Q para seleccionar la mejor acción
        siguiente (argmax) y para estimar su valor (max), lo que introduce un sesgo
        positivo de sobreestimación. Double Q-learning mantiene dos tablas independientes
        (Q_A y Q_B) y desacopla la selección de la evaluación.
    """

    def __init__(
        self,
        bins: tuple[int, int],
        n_actions: int,
        alpha: float,
        gamma: float,
        rng: np.random.Generator,
    ):
        self.bins = tuple(int(b) for b in bins)
        self.n_actions = int(n_actions)
        self.learning_rate = float(alpha)
        self.discount_rate = float(gamma)
        self.rng = rng

        # Dos estimadores independientes Q_A(s, a) y Q_B(s, a) inicializados a cero
        self.q_table_a = np.zeros((*self.bins, self.n_actions), dtype=np.float64)
        self.q_table_b = np.zeros((*self.bins, self.n_actions), dtype=np.float64)

    @property
    def q_table(self) -> np.ndarray:
        """Tabla Q combinada (promedio de Q_A y Q_B) para visualización de V(s) y política."""
        return 0.5 * (self.q_table_a + self.q_table_b)

    def select_action(self, state_d: tuple[int, int], epsilon: float) -> int:
        """Política epsilon-greedy sobre la suma Q_A(s, a) + Q_B(s, a) (van Hasselt, 2010)."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.n_actions))
        combined_q = self.q_table_a[state_d] + self.q_table_b[state_d]
        return int(np.argmax(combined_q))

    def update_q_table(
        self,
        state_d: tuple[int, int],
        action: int,
        next_state_d: tuple[int, int],
        reward: float,
        terminated: bool,
    ) -> None:
        """Con probabilidad 0.5 actualiza Q_A evaluando con Q_B; con 0.5 actualiza Q_B con Q_A."""
        if self.rng.random() < 0.5:
            # 1. Q_A elige la acción óptima en s'
            best_action = int(np.argmax(self.q_table_a[next_state_d]))
            # 2. Q_B valora esa acción (desacoplamiento selección vs. evaluación)
            next_q = 0.0 if terminated else float(self.q_table_b[next_state_d][best_action])
            td_target = reward + self.discount_rate * next_q
            self.q_table_a[state_d][action] += self.learning_rate * (
                td_target - self.q_table_a[state_d][action]
            )
        else:
            # 1. Q_B elige la acción óptima en s'
            best_action = int(np.argmax(self.q_table_b[next_state_d]))
            # 2. Q_A valora esa acción
            next_q = 0.0 if terminated else float(self.q_table_a[next_state_d][best_action])
            td_target = reward + self.discount_rate * next_q
            self.q_table_b[state_d][action] += self.learning_rate * (
                td_target - self.q_table_b[state_d][action]
            )

    def save_q_table(self, filename: str) -> None:
        """Guarda ambas tablas apiladas en un único archivo .npy."""
        stacked = np.stack([self.q_table_a, self.q_table_b], axis=0)
        with open(filename, "wb") as f:
            np.save(f, stacked)

    def read_q_table(self, filename: str) -> None:
        """Carga Q_A y Q_B desde el archivo .npy guardado."""
        with open(filename, "rb") as f:
            stacked = np.load(f)
        self.q_table_a = stacked[0]
        self.q_table_b = stacked[1]