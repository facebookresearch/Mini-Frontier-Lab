"""Elementary word-problem relevance score for pool documents (keyword heuristic; no model involved).
pos: everyday-quantity / school word-problem vocabulary; neg: advanced-math and code markers; ques: question forms.
score = (pos - 2*neg) per 1k chars, scaled down for texts with few digits or few question forms."""
import re
POS = re.compile(r"\b(how many|how much|how long|how far|how old|how fast|how tall|what percent|what fraction|per hour|per minute|per second|per day|per week|per year|km/h|mph|kilomet(?:er|re)s?|met(?:er|re)s?|centimet(?:er|re)s?|millimet(?:er|re)s?|cm|km|miles?|feet|foot|inch(?:es)?|yards?|hours?|minutes?|seconds?|days?|weeks?|months?|dollars?|cents?|rupees?|percent(?:age)?|years? old|lit(?:er|re)s?|gallons?|kilograms?|kg|grams?|pounds?|ounces?|square (?:feet|met(?:er|re)s|units|inches|cm|centimet(?:er|re)s|yards|miles)|cubic|degrees|perimeter|circumference|radius|diameter|rectangle|rectangular|triangle|polygon|circle|cube|cylinder|consecutive|integers?|whole numbers?|remainder|divisible|multiples?|factors?|divisors?|gcd|gcf|lcm|greatest common|least common|ratio|proportion|average|mean|median|mode|discount|profit|loss|interest|tax|tip|price|cost|costs|sells?|buys?|bought|sold|paid|pays?|earns?|saves?|spends?|spent|speed|distance|travels?|drives?|walks?|runs?|train|car|boat|apples?|oranges?|marbles?|balls?|books?|pencils?|students?|boys?|girls?|children|people|tickets?|coins?|digits?|fractions?|decimals?|simplify|evaluate|calculate|convert|odd|even|prime|altogether|in total|total|each|twice|thrice|half|third|quarter|remaining|left over|shared?|equally|mixture|arithmetic sequence|geometric sequence|nth term|sum of|product of|difference|quotient|area|volume|length|width|height|angles?|sides?|probability|arrangements?|combinations?|permutations?|handshakes?|diagonals?|ages?|older|younger|faster|slower|taller|shorter|more than|less than|fewer than|at least|at most|exponents?|square root|hypotenuse|pythagorean|factorial|clock|tank|pipes?|workers?|bags?|boxes|box|rows?|pages?|legs|wheels|squares?|sequence|pattern|sum|equation|unknown|number)\b", re.I)
NEG = re.compile(r"(\\int|\\partial|\\nabla|\\mathbb|\\lim|\\sum_|\\mathcal|\\otimes|\\infty|\\begin\{(?:pmatrix|bmatrix|align)|\b(?:theorem|lemma|proof|proves?|corollary|eigen\w*|matri(?:x|ces)|derivatives?|integrals?|integration|differentia\w*|topolog\w*|manifold|homomorphism|isomorphi\w*|hilbert|fourier|laplace|tensor|regression|algorithm|converge\w*|continuous|vector space|subspace|polynomial ring|galois|cauchy|riemann|lebesgue|banach|quantum|entropy|gradient|jacobian|hessian|hypothesis|p-value|standard deviation|variance|random variable|distribution|logarithm\w*|asymptot\w*|complex numbers?|trigonometric|sin|cos|tan|limit|infinity|induction|bijection|injective|surjective|group theory|subgroup|modulo|congruen\w*|vectors?|scalar|determinant|kernel|def|import|return|function|class|array|loop|variable)\b)", re.I)
QUES = re.compile(r"\?|\b(?:find the|calculate|determine|compute|solve|what is|what are|how many|how much|how long|how far)\b", re.I)
DIG = re.compile(r"\d")
def score(t):
    """returns (score, pos, neg, digit density, question forms per 1k chars)"""
    n = max(len(t), 300)
    p = len(POS.findall(t)); q = len(NEG.findall(t)); d = len(DIG.findall(t)); u = len(QUES.findall(t))
    dens = d / n
    qd = u / (n / 1000.0)
    s = (p - 2.0 * q) / (n / 1000.0)
    if s > 0:
        s *= min(1.0, dens / 0.03) * (0.5 + 0.5 * min(1.0, qd / 1.0))
    return s, p, q, dens, qd
