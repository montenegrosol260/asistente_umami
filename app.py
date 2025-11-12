import gradio as gr
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np # FAISS necesita esta librería

print("--- [PASO 1] Iniciando la aplicación del asistente... ---")

#  CARGAR LA BASE DE CONOCIMIENTO 
print("--- [PASO 2] Cargando la base de datos (articulos_sulforafano.json)... ---")

with open('articulos_sulforafano.json', 'r', encoding='utf-8') as f:
    # articulos es una lista de diccionarios (ej: [{"titulo": "...", "resumen": "..."}, ...])
    articulos = json.load(f)

# Creamos dos listas:
# 1. 'resumenes': Solo el texto, para que la IA lo analice.
# 2. 'info_articulos': El texto formateado y bonito para mostrar al usuario.
resumenes = []
info_articulos = []

for articulo in articulos:
    # Añadimos solo el texto del resumen a esta lista
    resumenes.append(articulo['abstract'])
    
    # Añadimos el texto formateado a esta lista
    info_articulos.append(f"**Título:** {articulo['titulo']}\n**Resumen:** {articulo['abstract']}\n\n")

print(f"--- [PASO 3] Se cargaron {len(resumenes)} resúmenes. ---")


# --- PREPARAR AL "BIBLIOTECARIO INTELIGENTE" (Embeddings + FAISS) ---

print("--- [PASO 4] Cargando el modelo de 'embeddings' (all-MiniLM-L6-v2)... ---")
# Esto carga el modelo que convierte texto en números (vectores)
modelo_emb = SentenceTransformer('all-MiniLM-L6-v2')

print("--- [PASO 5] Creando los 'embeddings' (fichas) para los resúmenes... ---")
# Convertimos cada resumen de tu .json en un vector numérico
embeddings_resumenes = modelo_emb.encode(resumenes, show_progress_bar=True)

print("--- [PASO 6] Creando el 'catálogo' de búsqueda (FAISS)... ---")
# Creamos la base de datos vectorial (el "catálogo") con las fichas
# Le decimos a FAISS cómo son nuestros vectores (embeddings_resumenes.shape[1])
index = faiss.IndexFlatL2(embeddings_resumenes.shape[1])
# Añadimos todos los vectores al catálogo
index.add(embeddings_resumenes.astype(np.float32)) # FAISS prefiere el formato float32

print("--- [PASO 7] ¡Asistente listo para recibir preguntas! ---")


# --- LA FUNCIÓN DE BÚSQUEDA (El Bibliotecario en acción) ---
# Esta es la función que hace la búsqueda
def buscar_evidencia(pregunta_usuario):
    
    # 1. Convertimos la pregunta del usuario en un vector (ficha)
    embedding_pregunta = modelo_emb.encode([pregunta_usuario])
    
    # 2. Buscamos en el "catálogo" (FAISS) las 3 fichas más similares
    # D = distancias (qué tan lejos), I = índices (cuáles son)
    D, I = index.search(embedding_pregunta.astype(np.float32), 3) # Pedimos los 3 mejores resultados
    
    # 3. Recopilamos los resultados
    resultados_texto = []
    for i in I[0]: # I[0] es la lista de los 3 índices [ej: 5, 42, 19]
        # Usamos el índice 'i' para tomar el texto bonito de 'info_articulos'
        resultados_texto.append(info_articulos[i])
        
    return resultados_texto


# --- LA FUNCIÓN PRINCIPAL DEL CHAT ---
# Esta función conecta la Búsqueda con el chat
def responder(pregunta, historial_chat):
    
    print(f"Recibida pregunta: {pregunta}")
    
    # 1. Usamos al "Bibliotecario" para encontrar la evidencia
    evidencia_encontrada = buscar_evidencia(pregunta)
    
    # 2. Construimos la respuesta que verá el usuario
    # (¡Por ahora no usamos IA! Solo mostramos la evidencia directa)
    # Este es el paso de "Retrieval" (Recuperación)
    respuesta = "¡Hola! Basado en los artículos que tengo, esto es lo que encontré:\n\n"
    respuesta += "--- EVIDENCIA 1 ---\n"
    respuesta += evidencia_encontrada[0]
    respuesta += "--- EVIDENCIA 2 ---\n"
    respuesta += evidencia_encontrada[1]
    respuesta += "--- EVIDENCIA 3 ---\n"
    respuesta += evidencia_encontrada[2]

    # 3. Devolvemos la respuesta al chat
    return respuesta


# --- CREAR LA INTERFAZ WEB CON GRADIO ---
print("--- [PASO 8] Creando la interfaz web con Gradio... ---")

with gr.Blocks(title="Asistente UMAMI (Sulforafano)") as demo:
    gr.Markdown("# 🥦 Asistente de Evidencia Científica (Sulforafano)")
    gr.Markdown("Escribe tu pregunta sobre el sulforafano y te mostraré los 3 resúmenes más relevantes de PubMed.")
    
    # Creamos el componente de chatbot
    chatbot = gr.Chatbot(label="Chat")
    
    # Creamos la caja de texto para la pregunta
    pregunta_txt = gr.Textbox(label="Tu Pregunta", placeholder="Ej: ¿Qué efectos tiene el sulforafano en la diabetes?")
    
    # Creamos un botón para enviar
    btn_enviar = gr.Button("Enviar Pregunta")
    
    # --- CONECTAR LOS BOTONES A LAS FUNCIONES ---
    
    # Esta función se ejecutará cuando alguien haga clic en "Enviar"
    def al_enviar(pregunta, historial):
        # Llama a nuestra función 'responder'
        respuesta = responder(pregunta, historial)
        # Añade la pregunta y la respuesta al historial
        historial_nuevo = historial + [[pregunta, respuesta]]
        # Devuelve el historial actualizado y borra la caja de texto
        return historial_nuevo, ""

    # Conectamos el botón de enviar
    btn_enviar.click(
        fn=al_enviar,
        inputs=[pregunta_txt, chatbot],
        outputs=[chatbot, pregunta_txt] # Devuelve a chatbot Y a pregunta_txt
    )
    
    # Hacemos que "Enter" también funcione
    pregunta_txt.submit(
        fn=al_enviar,
        inputs=[pregunta_txt, chatbot],
        outputs=[chatbot, pregunta_txt]
    )

# --- LANZAR LA APLICACIÓN ---
print("--- [PASO 9] Lanzando la aplicación... ---")
demo.launch()