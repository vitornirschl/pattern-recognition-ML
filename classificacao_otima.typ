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
&= I_(psi(x) = 0) eta(x) + I_(psi(x) = 1) (1 - eta(x))
$
em que $I$ é a _função indicadora_.

== Classificadores de Bayes
#definition[
  Um classificador de Bayes é definido como aquele que minimiza o erro de classificação,
  $
  psi^* = arg min_(psi in cal(C)) P(psi(X) != Y)
  $
  em que $cal(C)$ é o conjunto de todos classificadores Borel-mensuráveis sob consideração.
] #sidenote[Note que nada afirmamos sobre a unicidade do classificador. Pode haver mais de um classificador de Bayes - de fato, existem infinitos!]

Observe que, para $Y in {0, 1}$,
$
  epsilon[psi] = P(psi(X) != Y) = E[abs(psi(X) - Y)] = E[abs(psi(X) - Y)^2]
$
ou seja, um classificador de Bayes também é o classificador MMSE (com menor erro quadrático médio) e MAD (com mínimo desvio absoluto) entre os classificadores.

#theorem("O classificador de Bayes")[
  O classificador
  $
    psi^*(x) = arg max_i P(Y = i | X = x) = cases(
    1", " & eta(x) > 1/2,
    0", " & "caso contrário"
  )
  $
  é um classificador de Bayes.
]<teo:classificador_bayes>
#proof[
  Para mostrar que $psi^*$ é um classificador de Bayes, mostraremos que $epsilon[psi] >= epsilon[psi^*] forall psi in cal(C)$.
  Mas ora, sendo verdade que
  $
    epsilon[psi] = E[epsilon[psi|X]] = limits(integral)_(x in RR^d) epsilon[psi|X = x] p(x) dif x
  $
  basta mostrar que $epsilon[psi|X = x] >= epsilon[psi^*|X = x] forall x in RR^d, psi in cal(C)$. Usando que $epsilon[psi|X = x] = I_(psi(x) = 0) eta(x) + I_(psi(x) = 1) (1 - eta(x))$, escrevemos, para algum $x in RR^d$,
  $
  epsilon[psi^*|X = x] - epsilon[psi|X = x] = eta(x)(I_(psi^*(x) = 0) - I_(psi(x) = 0)) +\
  + (1 - eta(x))(I_(psi^*(x) = 1) - I_(psi(x) = 1))
  $
  mas, evidentemente, $I_(psi(x) = 0) = 1 - I_(psi(x) = 1)$, logo
  $
    I_(psi^*(x) = 0) - I_(psi(x) = 0) = -(I_(psi^*(x) = 1) - I_(psi(x) = 1))
  $
  e, então,
  $
  epsilon[psi^*|X = x] - epsilon[psi|X = x] = (2 eta(x) - 1)(I_(psi^*(x) = 0) - I_(psi(x) = 0)) =>\
  => epsilon[psi^*(x) | X = x] = epsilon[psi|X = x] + (2 eta(x) - 1)(I_(psi^*(x) = 0) - I_(psi(x) = 0))
  $
  Aqui, temos duas possibilidades. Se $eta(x) > 1/2$, então $psi^*(x) = 1$ e $I_(psi^*(x) = 0) = 0$, logo o termo à direita será necessariamente não-positivo. Se $eta(x) <= 1/2$, então $psi^*(x) = 0$ e $I_(psi^*(x) = 0) = 1$, logo o termo à direita também será, necessariamente, não-positivo. Portanto, segue que
  $
  epsilon[psi^*(x) | X = x] <= epsilon[psi(x) | X = x] thin forall x in RR^d, psi in cal(C)
  $
]

Note que o Classificador de Bayes é definido localmente (para cada $x in RR^d$) e, consequentemente, ele minimiza o erro global também. Logo, o classificador de Bayes é o preditor local e global ótimo simultaneamente.
O limite de decisão aqui é o conjunto ${x in RR^d | eta(x) = 1/2}$. Além disso, no @teo:classificador_bayes, atribuímos o limite de decisão à classe 0, mas sua demonstração mostra que não precisava ser assim - poderia ter sido atribuído à classe 1, ou dividido entre ambas. Todos esses seriam classificadores ótimos.
Há várias formas de se obter um classificador de Bayes. O classificador do @teo:classificador_bayes é equivalente a
$
  psi^*(x) = cases(
  1", " & eta(x) > 1 - eta(x),
  0", " & "caso contrário"
) quad forall x in RR^d
$
donde segue que
$
  psi^*(x) = cases(
  1", " & P(Y = 1)p(x|Y = 1) > P(Y = 0)p(x|Y = 0),
  0", " & "caso contrário"
) quad forall x in RR^d
$
de modo que um classificador de Bayes pode ser determinado comparando, em cada ponto de $RR^d$, as densidades condicionais de classe ponderadas. O limite de decisão ótima é o conjunto de pontos em que essas funções se interseccionam.

Manipulando um pouco mais essa expressão,
$
  P(Y = 1)p(x|Y = 1) > P(Y = 0)p(x|Y = 0) <=>\
<=>ln (p(x|Y = 1))/(p(x|Y = 0)) > ln (P(Y = 0))/(P(Y = 1))
$
temos que
$
psi^*(x) = cases(
  1", " & D^* > k^*,
  0", " & "caso contrário"
) quad forall x in RR^d
$
em que definimos o discriminante ótimo
$
D^* = ln (p(x|Y = 1))/(p(x|Y = 0))
$
com o limite ótimo
$
k^* = ln (P(Y = 0))/(P(Y = 1))
$
O discriminante ótimo é também conhecida como o logaritmo da razão de verossimilhanças (_log-likelihood ratio_). Nos casos em que $p(x|Y = 1) = 0$ ou $p(x|Y = 0) = 0$, definimos $D^*(x)$ como sendo $-oo$ ou $oo$, respectivamente.

