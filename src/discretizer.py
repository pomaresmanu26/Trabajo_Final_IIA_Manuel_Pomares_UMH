import numpy as np


class StateDiscretizer:
    """Convierte el estado continuo (posición, velocidad) de MountainCar-v0
    en una tupla de índices enteros (pos_idx, vel_idx) para indexar una tabla Q.
    Esto es imprescindible para poder aplicar algoritmos tabulares, ya que si no
    tendriamos que pasar a DQN. Dividimos el espacio de estados en 20x20, como
    habiamos definido y en los hiperparametros
    """

    def __init__(self, low: np.ndarray, high: np.ndarray, bins: tuple[int, int] = (20, 20)):
        """
        Constructor de la clase StateDiscretizer, la que nos sirve para discretizar el entorno continuo

        :param low: Low es un array con los infimos de los estados continuos, en este caso hay dos solo y valdra [-1.2, -0.07]
        :param high: Lo mismo, pero el máximo, que es [0.6, 0.07]. El primero es la posición, el segundo la velocidad
        :param bins: Es el numero de celdas en la que se dividira cada variable continua igual, 2 tamaños.
        """
        self.low = np.asarray(low, dtype=np.float64)#Los limites este inferior
        self.high = np.asarray(high, dtype=np.float64)#Y este superior del entorno, convertidas a array de numpy y a float64, por si acaso
        self.bins = tuple(int(b) for b in bins)#Convierte cada valor de bin a entero y los mete en una tupla

        """
        Ahora, generamos puntos equiespaciados entre el minimo y el maximo que tenemos, segun el numero de celdas (estaodos) que queremos
        Le sumamos 1 porque el tercer parametro funciona como numero de cortes, como lo que queremos es tener bins celdas, pues sumamos un corte extra
        Quitamos por ultimo los bordes porque la funcion discretizadora de numpy no los necesita (y asi tambien evitamos fueras de rango)
        """
        self.pos_bins = np.linspace(self.low[0], self.high[0], self.bins[0] + 1)[1:-1]
        self.vel_bins = np.linspace(self.low[1], self.high[1], self.bins[1] + 1)[1:-1]

    def discretize_state(self, state: np.ndarray) -> tuple[int, int]:
        """
        Es la que devuelve los estados discretizados, a partir de estados continuos y los parametros de numero de separaciones que ya habiamos definido antes
        Recibe el estado actual, y lo discretiza. Se usara para cada vez que hagamos un paso de la simulación

        :param state: El estado actual, con la posicion y la velocidad continuas.
        :return: La posicion y la velocidad discretizada, en forma de tupla, como llego.
        """
        position, velocity = state#Los dos valores continuos, la posicion y la velocidad del entorno
        return (
            int(np.digitize(position, self.pos_bins)),#Devuelve la posicion
            int(np.digitize(velocity, self.vel_bins)),#Y la velocidad dentro del intervalo discreto que caigan
        )


    @property #Permite consultar n_states como un atributo osea sin (), nada mas
    def n_states(self) -> int:
        """Número total de estados discretos en la rejilla (ej. 20 x 20 = 400)."""
        return int(self.bins[0] * self.bins[1]) #Devuelve el tamaño de las filas por las columnas, es decir, el tamaño de la tabla Q

