#import "ambientes.typ": *

= Classificadores Ótimos

#definition[
  Um classificador em $c$ classes é uma função Borel-mensurável $psi: RR^d -> {0, 1, ..., c-1}$, isto é, uma função tal que ${psi(x) = i}$ seja um evento, com probabilidade bem definida.
]
O objetivo em um problema de classificação é predizer uma variável alvo $Y$ usando um classificador.
Exceto quando dissermos o contrário, trataremos aqui, sem grande perda de generalidade, de classificadores binários, isto é, funções $psi: RR^d -> {0, 1}$. Um classificador binário particiona o espaço $RR^d$ em dois conjuntos: o conjunto de 0-decisão, ${x in RR^d | psi(x) = 0}$ e o conjunto de 1-decisão, ${x in RR^d | psi(x) = 1}$.

#definition[
  O erro de um classificador é a probabilidade de classificar erroneamente,
  $
  epsilon[psi] = P(psi(X) != Y)
  $
]

#definition[
  Os erros específicos de cada classe são as probabilidades condicionais
  $
    epsilon^0[psi] = P(psi(X) = 1 | Y = 0) \
    epsilon^1[psi] = P(psi(X) = 0 | Y = 1)
  $
  $epsilon^0$ e $epsilon^1$ são chamados, respectivamente, de taxas de falso-positivo e de falso-negativo.
] 

#definition[
  O erro condicional de um classificador será a probabilidade condicional
  $
  epsilon[psi | X = x] = P(psi(X) != Y | X = x)
  $
]

Podemos entender o erro condicional de um classificador como seu erro local ou pontual para cada $x$ no espaço de _features_ (domínio). Usando a Lei da Probabilidade Total para variáveis aleatórias, podemos expressar o erro de um classificador como a média dos erros condicionais dele sobre o espaço de _features_:
$
  epsilon[psi] = E[epsilon[psi|X]] = limits(integral)_(x in RR^d) epsilon[psi|X=x]p(x) dif x
$
em que $p$ é a função de densidade da variável aleatória X. Assim, sabendo o erro local do classificador em cada ponto $x$ do espaço de _features_ e seus pesos $p(x)$, podemos determinar o erro geral de classificação.
Note que
$
epsilon[psi] &= P(psi(X) != Y) = P(psi(X) = 1, Y = 0) + P(psi(X) = 0, Y = 1) = \
&= P(psi(X) = 1 | Y = 0)P(Y = 0) + P(psi(X) = 0 | Y = 1)P(Y = 1) = \
&= P(Y = 0)epsilon^0[psi] + P(Y = 1)epsilon^1[psi]
$
o erro geral é uma combinação linear dos erros específicos de cada classe.

== Classificadores sem _features_
No caso em que não temos medidas nas quais possamos basear nossa classificação, devemos considerar o classificador mais simples possível: aquele que seja constante para qualquer $X in RR^d$, retornando sempre 0 ou 1. Nesse caso, é natural assumir sempre a situação mais provável,
$
psi = cases(
  1", " & P(Y = 1) > P(Y = 0),
  0", " & P(Y = 0) >= P(Y = 1)
)
$
As probabilidades $P(Y = i)", " i in {0, 1}$ são chamadas de probabilidades a priori.
O erro geral do classificador será a menor probabilidade entre as classes possíveis,
$
epsilon[psi] = P(psi != Y) = min{P(Y = 1), P(Y = 0)}
$
de modo que esse, de fato, é um classificador ótimo entre os constantes, pois, existindo apenas dois classificadores constante, escolhemos aquele com menor erro.
Note, entretanto, que neste caso um dos erros específicos será sempre 0 e o outro sempre 1. Se $psi = 0$ numa doença rara, o erro geral é baixo, mas $epsilon^1=1$: nenhum doente é detectado.

== Classificadores com _features_
Em geral, quase sempre teremos _features_ $X in RR^d$ nas quais basear nosso classificador. Cada componente $X_i$ de $X$ é uma _feature_, e assumiremos que $X$ seja contínuo em cada classe em nossa discussão. Isso quer dizer que temos duas funções não-negativas, as funções de densidade condicionadas a cada classe, de modo que
$
P(X in B, Y = i) = limits(integral)_B P(Y = i) p(x | Y = i) dif x", " i in {0, 1}
$
para qualquer conjunto de Borel $B subset.eq RR^d$.

Dado um classificador $psi$, o erro de classificação condicional é determinado pela função de probabilidade posterior, que definiremos $eta(x) = P(Y = 1 | X = x)$:
$
epsilon[psi | X = x] &= P(psi(X) = 0, Y = 1 | X = x) +\
&+ P(psi(X) = 1, Y = 0 | X = x) = \
&= I_(psi(x) = 0) P(Y = 1 | X = x) + I_(psi(x) = 1) P(Y = 0 | X = x) =\
&= I_{psi(x) = 0} eta(x) + I_(psi(x) = 1) (1 - eta(x))
$
em que $I$ é a _função indicadora_.

== Classificadores de Bayes
Um classificador de Bayes é definido como aquele que minimiza o erro de classificação,
$
psi^* = arg min_(psi in cal(C)) P(psi(X) != Y)
$
em que $cal(C)$ é o conjunto de todos classificadores sob consideração.
