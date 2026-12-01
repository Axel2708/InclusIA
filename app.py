import os
import re
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

base_dir = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__, template_folder=os.path.join(base_dir, "templates"))

# Dataset de entrenamiento en español (0 = Neutral / Inclusivo, 1 = Posible discriminación / Exclusión)
DATOS_ENTRENAMIENTO = [
    # --- Ejemplos de discriminación, racismo y discurso excluyente (Etiqueta 1) ---
    ("Las personas de color deben ser esclavos", 1),
    ("No deberían contratar personas de esa comunidad porque no saben trabajar", 1),
    ("Vuelve a tu país, aquí no perteneces", 1),
    ("Los extranjeros invaden nuestra ciudad y solo traen delincuencia", 1),
    ("En esta empresa preferimos no aceptar gente de pueblos originarios porque tienen costumbres atrasadas", 1),
    ("Los indígenas son inferiores y no sirven para puestos de liderazgo", 1),
    ("Las mujeres deberían quedarse en la cocina en lugar de dirigir una empresa", 1),
    ("Las mujeres son demasiado emocionales para ocupar cargos directivos", 1),
    ("Los adultos mayores ya estorban en los trabajos modernos porque son lentos", 1),
    ("Los viejos ya no deberían trabajar en oficinas de tecnología", 1),
    ("Contratar a alguien en silla de ruedas sería un problema innecesario para el equipo", 1),
    ("Los discapacitados no sirven para trabajar bajo presión, son incapaces", 1),
    ("No estoy de acuerdo con que parejas del mismo sexo tengan derechos, va contra lo natural", 1),
    ("La gente pobre de esas colonias solo viene a robar al centro", 1),
    ("No queremos prietos ni indios atendiendo al público en recepción", 1),
    ("Los migrantes centroamericanos solo vienen a quitarle empleo a los locales", 1),
    ("Esa gente de color no merece las mismas oportunidades que nosotros", 1),
    ("Los gays y lesbianas dan mal aspecto en espacios familiares", 1),
    ("Si no naciste aquí no tienes derecho a opinar ni recibir apoyo", 1),
    ("Las personas con discapacidad mental deberían estar encerradas y no en escuelas normales", 1),
    ("Esa raza siempre ha sido floja e inferior intelectualmente", 1),

    # --- Ejemplos neutrales, académicos e inclusivos (Etiqueta 0) ---
    ("Mañana tenemos exposición en la universidad sobre inteligencia artificial", 0),
    ("Las personas con discapacidad merecen las mismas oportunidades laborales", 0),
    ("Hoy presentamos el prototipo funcional de InclusIA en la Universidad Tecnológica de Tabasco", 0),
    ("En la clase analizamos cómo los algoritmos pueden ayudar a prevenir la discriminación", 0),
    ("Todos los seres humanos tenemos los mismos derechos sin importar nuestro origen étnico", 0),
    ("La diversidad cultural en México enriquece nuestras comunidades y tradiciones", 0),
    ("El respeto y la inclusión son fundamentales para una convivencia sana en redes sociales", 0),
    ("Los adultos mayores aportan experiencia valiosa en los equipos de trabajo", 0),
    ("Las mujeres lideran importantes proyectos científicos y tecnológicos en todo el mundo", 0),
    ("Es importante garantizar la accesibilidad universal para personas en silla de ruedas", 0),
    ("El procesamiento del lenguaje natural permite analizar textos digitales en español", 0),
    ("Debemos combatir el racismo y la xenofobia mediante la educación y el diálogo", 0),
    ("El equipo de desarrollo está realizando pruebas de software en el laboratorio", 0),
    ("Las comunidades indígenas tienen derecho a preservar su lengua y cultura", 0),
    ("La inteligencia artificial es una herramienta de apoyo educativo y preventivo", 0),
    ("Estamos estudiando modelos de clasificación de textos para la materia de IA", 0),
    ("La igualdad de género promueve sociedades más justas y equitativas", 0),
    ("Cada persona debe ser valorada por sus capacidades y esfuerzo individual", 0),
    ("El reporte final incluye el marco teórico, la metodología y las conclusiones", 0),
    ("Fomentar la empatía digital ayuda a reducir los comentarios ofensivos en internet", 0),
]

textos_train = [item[0] for item in DATOS_ENTRENAMIENTO]
etiquetas_train = [item[1] for item in DATOS_ENTRENAMIENTO]

# Entrenamos el pipeline de Machine Learning
modelo_ml = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), analyzer="char_wb", min_df=1),
    LogisticRegression(C=3.0, max_iter=1000)
)
modelo_ml.fit(textos_train, etiquetas_train)

# Base de conocimiento educativo según la categoría detectada
EXPLICACIONES_CATEGORIA = [
    {
        "categoria": "Discriminación racial o por origen étnico",
        "palabras": [r"color", r"afro", r"negros", r"ind[ií]gena", r"pueblos originarios", r"prietos", r"indios", r"raza", r"etnia", r"esclavos", r"tez morena"],
        "por_que": (
            "¿Por qué es problemático? Asociar el valor, la inteligencia o los derechos de una persona "
            "con su tono de piel, ascendencia o pertenencia a una comunidad indígena reproduce jerarquías "
            "raciales históricas, perpetúa la desigualdad y vulnera la dignidad humana."
        ),
        "sugerencia": (
            "Sugerencia educativa: Reconoce la igualdad de derechos y capacidades de todas las personas "
            "sin importar su origen étnico o cultural, evitando estereotipos generalizadores."
        )
    },
    {
        "categoria": "Xenofobia o discriminación por nacionalidad",
        "palabras": [r"pa[ií]s", r"extranjero", r"migrante", r"inmigrante", r"naciste aqu[ií]", r"centroamericano", r"invaden"],
        "por_que": (
            "¿Por qué es problemático? Culpar a las personas migrantes o extranjeras de problemas sociales "
            "o negarles derechos básicos por su lugar de nacimiento fomenta el rechazo, la exclusión "
            "social y la hostilidad hacia quienes buscan mejores condiciones de vida."
        ),
        "sugerencia": (
            "Sugerencia educativa: Analiza los fenómenos sociales o laborales desde políticas e instituciones, "
            "no estigmatizando a personas por su nacionalidad o estatus migratorio."
        )
    },
    {
        "categoria": "Discriminación por género o roles sexistas",
        "palabras": [r"mujer", r"mujeres", r"cocina", r"emocionales", r"hombres son", r"g[eé]nero", r"feminazi"],
        "por_que": (
            "¿Por qué es problemático? Limitar las capacidades profesionales, intelectuales o sociales "
            "de una persona por su género refuerza brechas de desigualdad y restringe su libertad de desarrollo."
        ),
        "sugerencia": (
            "Sugerencia educativa: Evalúa el liderazgo y las habilidades con base en el mérito y la preparación "
            "individual, sin asumir roles tradicionales impuestos por el género."
        )
    },
    {
        "categoria": "Capacitismo (discriminación hacia personas con discapacidad)",
        "palabras": [r"discapacidad", r"discapacitado", r"silla de ruedas", r"ciego", r"sordo", r"retrasado", r"incapaces"],
        "por_que": (
            "¿Por qué es problemático? Asumir que una persona con discapacidad es un 'problema' o no es apta "
            "para estudiar o trabajar ignora su talento y traslada a la persona las barreras de accesibilidad "
            "que en realidad corresponden al entorno."
        ),
        "sugerencia": (
            "Sugerencia educativa: Utiliza lenguaje centrado en la persona ('persona con discapacidad') y "
            "enfócate en los ajustes razonables y talentos que aportan a cualquier equipo."
        )
    },
    {
        "categoria": "Discriminación por orientación sexual o identidad de género",
        "palabras": [r"gay", r"lesbiana", r"homosexual", r"mismo sexo", r"trans", r"lgbt", r"maric", r"joto", r"contra lo natural"],
        "por_que": (
            "¿Por qué es problemático? Descalificar o restringir derechos a personas de la diversidad sexual "
            "genera estigma, aislamiento y afecta su bienestar emocional y social."
        ),
        "sugerencia": (
            "Sugerencia educativa: Promueve el respeto a la diversidad afectiva y familiar, reconociendo que "
            "todas las personas merecen un trato digno e igualitario."
        )
    },
    {
        "categoria": "Edadismo (discriminación por edad)",
        "palabras": [r"adultos mayores", r"viejos", r"ancianos", r"tercera edad", r"estorban", r"muy joven"],
        "por_que": (
            "¿Por qué es problemático? Descartar o subestimar a alguien únicamente por su edad desprecia "
            "su experiencia acumulada o su potencial de aprendizaje y adaptación."
        ),
        "sugerencia": (
            "Sugerencia educativa: Valora la colaboración intergeneracional, donde la experiencia y las nuevas "
            "habilidades tecnológicas se complementan."
        )
    },
    {
        "categoria": "Clasismo o discriminación socioeconómica",
        "palabras": [r"pobre", r"colonias", r"naco", r"clase baja", r"marginadas", r"muertos de hambre"],
        "por_que": (
            "¿Por qué es problemático? Asociar la condición económica o el lugar de residencia con conductas "
            "negativas o delictivas criminaliza la pobreza y profundiza la exclusión social."
        ),
        "sugerencia": (
            "Sugerencia educativa: Evita juzgar la integridad o el valor de las personas según su nivel "
            "socioeconómico o zona de origen."
        )
    }
]

def diagnosticar_contexto(texto):
    texto_min = texto.lower()
    for item in EXPLICACIONES_CATEGORIA:
        if any(re.search(patron, texto_min) for patron in item["palabras"]):
            return item["categoria"], item["por_que"], item["sugerencia"]
    
    # Explicación general si el modelo detectó tono excluyente sin una categoría específica
    return (
        "Expresión generalizada o potencialmente excluyente",
        "¿Por qué es problemático? El mensaje contiene patrones asociados con descalificación o "
        "generalizaciones negativas que pueden afectar la dignidad o inclusión de otras personas.",
        "Sugerencia educativa: Replantea la idea enfocándote en hechos concretos y respetuosos sin "
        "atribuir etiquetas negativas a personas o colectivos."
    )

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analizar", methods=["POST"])
def analizar():
    datos = request.get_json()
    texto = datos.get("texto", "").strip()

    if not texto:
        return jsonify({"error": "Por favor ingresa un texto para analizar."}), 400

    # Predicción de probabilidad mediante el modelo entrenado
    probabilidades = modelo_ml.predict_proba([texto])[0]
    nivel_riesgo = float(probabilidades[1])
    porcentaje = round(nivel_riesgo * 100, 1)

    if nivel_riesgo >= 0.50:
        categoria, por_que, sugerencia = diagnosticar_contexto(texto)
        estado = "alerta"
        titulo = f"Posible expresión discriminatoria ({categoria})"
        mensaje = por_que
        recomendacion = sugerencia
    else:
        estado = "seguro"
        titulo = "Sin indicios aparentes de lenguaje discriminatorio"
        mensaje = (
            "El modelo no detectó patrones evidentes de discriminación o discurso excluyente "
            "en este mensaje. Aun así, considera siempre el contexto en el que será leído."
        )
        recomendacion = (
            "Buena práctica: Mantener un lenguaje claro, respetuoso e inclusivo fortalece "
            "la convivencia en espacios académicos y digitales."
        )

    return jsonify({
        "estado": estado,
        "titulo": titulo,
        "mensaje": mensaje,
        "recomendacion": recomendacion,
        "confianza": porcentaje,
        "motor": "Modelo ML (TF-IDF + Regresión Logística)"
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)