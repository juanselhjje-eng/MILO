# MILO

Asistente personal local inspirado en JARVIS. Fase 1: cerebro Gemini, memoria SQLite,
carga de skills externas y consola interactiva.

## Requisitos

- Python 3.10+ (SDK oficial `google-genai` fijado a la rama 2.x para evitar los cambios incompatibles de la versión mayor 3).
- Una API key de Google AI Studio para Gemini.
- No se requiere infraestructura de pago ni servicios adicionales.

## Instalación

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Añade tu `GEMINI_API_KEY` en `.env`. No publiques ese archivo.

## Ejecutar

```bash
python main.py
```

Comandos disponibles: `/help`, `/skills`, `/memory`, `/refresh`, `salir`.

## Skills compatibles

Configura `SKILLS_DIR` para apuntar a la carpeta externa de skills.
MILO descubre recursivamente archivos `.md`, `.txt`, `.json` y `.py`.
Markdown, TXT y JSON pasan a formar parte del contexto de instrucciones.
Los scripts Python no se ejecutan automáticamente: para publicarlos como herramientas
se necesita un manifiesto vecino `nombre.tool.json` con `name`, `description`
y un esquema JSON `parameters`.

Ejemplo de manifiesto:

```json
{
  "name": "mi_herramienta",
  "description": "Describe qué hace la herramienta",
  "parameters": {
    "type": "object",
    "properties": {"consulta": {"type": "string"}},
    "required": ["consulta"]
  }
}
```

El cargador expone estas declaraciones a Gemini Function Calling y ofrece ejecución
explícita del script con argumentos JSON por stdin, tiempo límite y sin shell.
Los scripts externos son código no confiable: revísalos antes de habilitarlos.
En el ciclo conversacional, una herramienta solo se ejecuta si hay un aprobador interactivo configurado y el usuario autoriza esa invocación. Esto no convierte los scripts en un sandbox del sistema operativo.

## Memoria

SQLite guarda conversaciones y recuerdos estructurados en `MILO_DB_PATH`
(por defecto `data/milo.sqlite3`, excluido de Git). Los recuerdos se clasifican
como proyectos, preferencias o hechos y se actualizan por clave.

## Identidad visual

- Fondo: `#050505`
- Morado neón: `#A020F0`
- Violeta luminoso: `#D05BFF`
- Blanco: `#FFFFFF`

Las constantes están en `ui/theme.py`.

## Estructura

```
core/       cerebro, memoria y cargador de skills
modules/    futuras extensiones: PC, visión y WhatsApp
ui/         identidad visual y futura interfaz
assets/     recursos gráficos; coloca aquí logo.png
skills/     carpeta local para skills
main.py     consola interactiva
```

El único motor de IA integrado es Gemini mediante el SDK oficial `google-genai`.
El modelo predeterminado es `gemini-3.8-flash`, listado por Google con nivel gratuito
de entrada y salida para solicitudes estándar y diseñado para agentes autónomos.
Las cuotas y la disponibilidad dependen de región y cuenta; revisa la
[tabla oficial de precios](https://ai.google.dev/gemini-api/docs/pricing).


## Equipo de subagentes

MILO incluye un orquestador principal y cuatro especialistas:

- **Investigador**: síntesis, búsqueda técnica y documentación.
- **Desarrollador**: arquitectura, revisión de código, Git/GitHub y depuración.
- **Operador de PC**: Linux/Ubuntu, terminal, archivos y automatización local.
- **Gestor Diario**: estudio, correos, agenda y tareas personales.

El orquestador realiza una llamada de planificación, valida el plan contra una lista
cerrada de agentes y un máximo configurable, ejecuta subtareas en secuencia por defecto
(o en paralelo si se construye con `parallel=True`) y realiza una llamada final de síntesis.
Las tareas duplicadas, agentes desconocidos y subtareas vacías o excesivamente largas se
descartan. Los especialistas no reciben una referencia al orquestador, por lo que no
pueden iniciar delegaciones recursivas.

Cada especialista comparte el cliente `google-genai` de MILO, tiene acceso de solo
lectura a proyectos, preferencias e historial, y carga únicamente las skills que coinciden
con su especialidad. Los scripts externos siguen sujetos al mismo callback de aprobación
de MILO. Sin aprobador, no se ejecutan. Los subagentes no escriben directamente en la
memoria: el orquestador guarda una sola interacción de usuario y una respuesta consolidada.

En la consola, usa `/agents` para consultar estado, ejecuciones, llamadas Gemini,
última subtarea, skills relevantes y errores por especialista.

