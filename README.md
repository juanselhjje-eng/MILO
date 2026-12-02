# MILO

Asistente personal local inspirado en JARVIS. Incluye cerebro Gemini, memoria SQLite,
skills externas, orquestador multiagente y capacidades opcionales de escritorio y visión.

## Requisitos e instalación

- Python 3.10 o 3.11.
- Una API key de Google AI Studio para Gemini.
- Linux o Windows con sesión gráfica para captura y control local.
- Sin servicios de pago adicionales; las cuotas gratuitas Gemini dependen de región y cuenta.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Configura `GEMINI_API_KEY` en `.env` y no publiques ese archivo.

**Nota OpenCV/MediaPipe:** MediaPipe 0.10.21 declara `opencv-contrib-python` como
dependencia y se añade también `opencv-python-headless` para instalaciones sin GUI.
Ambos distribuyen el módulo `cv2`; MILO fija ambos en 4.11.0.86 y no usa `cv2.imshow`.
Mantén alineadas las versiones y no instales otra distribución OpenCV en el mismo entorno.

## Consola

Ejecuta `python main.py`. Comandos: `/help`, `/skills`, `/memory`, `/refresh`,
`/agents`, `/vision`, `/pc-status`, `/pc-resume`, `/pc-pause`, `salir`.

## Capacidades de Fase 2

- `screen_vision.py`: MSS, downscaling/JPEG y análisis Gemini de fotogramas clave
  en secuencia acotada. No es una sesión Gemini Live de vídeo continuo.
- `pc_control.py`: PyAutoGUI, coordenadas 0–1000, acciones de ratón/teclado y kill-switch.
- `camera_gestures.py`: OpenCV/MediaPipe, seguimiento de mano, puntero con índice,
  pinza para clic y gesto de dos dedos para Alt+Tab.

Importar o construir estos módulos no abre cámara, pantalla ni backend de ratón/teclado.
`/vision` realiza un sondeo real de cámara; `/pc-status` solo consulta dependencias
y sesión, sin importar PyAutoGUI. La cámara no persiste fotogramas y se libera al terminar.

El control PC empieza pausado. Usa `/pc-resume` localmente para reanudarlo;
`/pc-pause` activa el kill-switch. Gemini no puede reanudar el control por sí mismo.
Clic, doble clic, clic derecho y hotkeys requieren aprobación en consola; hotkeys
destructivos también fuerzan aprobación. La cámara y la detección por gestos empiezan
desactivadas; clic y cambio de ventana por gesto requieren habilitación expresa además
de la aprobación del PCControl.

### Activar seguimiento de gestos desde código local

La cámara no se abre por las herramientas del modelo. Para iniciar seguimiento, el usuario
debe activar expresamente la cámara y el tracker desde el proceso local:

```python
from modules.camera_gestures import CameraGestures
from modules.pc_control import PCControl

def approve(action, details):
    answer = input(f"¿Autorizar {action} {details}? [y/N]: ")
    return answer.strip().lower() in {"y", "yes", "s", "si", "sí"}

pc = PCControl(approval_callback=approve)
pc.resume()  # decisión explícita del operador local
gestures = CameraGestures(control=pc, allow_click=True)
gestures.enable()  # opt-in explícito para activar el seguimiento
try:
    report = gestures.run_realtime(duration_seconds=30, max_frames=900)
finally:
    gestures.stop()
    pc.pause()
```

El ejemplo ejecuta un ciclo acotado, no un daemon infinito. El movimiento solo funciona
mientras PCControl esté reanudado; los clics por pinza continúan solicitando aprobación.
Para cambiar ventanas se debe establecer además `allow_window_switch=True`.

El agente SysAdmin tiene herramientas Gemini nativas para estado, análisis visual,
movimiento, clic, escritura, hotkeys, scroll y pausa. Todas operan en el equipo donde
corre MILO, no sobre un ordenador remoto. La automatización local no es un sandbox OS:
mantén el equipo bajo supervisión.

## Skills externas y subagentes

Configura `SKILLS_DIR` para archivos `.md`, `.txt`, `.json` y scripts Python con
manifiesto `.tool.json`. Los scripts requieren aprobación, timeout y entorno reducido;
no son un sandbox del sistema operativo.

MILO incluye investigador, desarrollador, operador de PC y gestor diario. El orquestador
valida planes y limita la delegación; los especialistas no delegan recursivamente.

## Identidad visual

- Fondo: `#050505`
- Morado neón: `#A020F0`
- Violeta: `#D05BFF`
- Blanco: `#FFFFFF`

El modelo predeterminado es `gemini-3.8-flash`.
