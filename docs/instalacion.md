# Instalación y verificación — Windows y Linux

Guía para dejar una máquina nueva lista para ejecutar el proyecto. Cubre
Windows y Linux, crea el entorno Conda, instala PyTorch CPU, Stable-Baselines3,
CraftGround y verifica el entorno con `scripts/preflight.py`.

**No lanza Minecraft** salvo el smoke final opcional.

---

## 1. Requisitos comunes

| Componente | Versión / requisito |
|---|---|
| Git | Cualquiera reciente |
| Miniforge / Conda | Recomendado |
| Python | 3.11 |
| JDK | 21 completo (`java` y `javac`) |
| CMake | >= 4.2 en Windows; >= 3.28 en Linux |
| Compilador C++ | Visual Studio Build Tools en Windows; `build-essential` en Linux |
| CraftGround | 2.7.4 |
| PyTorch | >= 2.0, CPU |
| Stable-Baselines3 | >= 2.4, < 3 |
| TensorBoard | >= 2.12 |
| psutil | >= 5.9 |
| RAM | 8 GB recomendado |
| Disco | ~5 GB libres para entorno, builds y runs |
| Puerto | 8023 libre |

Minecraft objetivo: **Java 1.21.0**, vía CraftGround con `mc_version="1.21"`.

---

## 2. Clonar el repositorio

```bash
git clone git@github.com:Vicente-021/ProyectoRL.git
cd ProyectoRL
git checkout main
```

Alternativa HTTPS:

```bash
git clone https://github.com/Vicente-021/ProyectoRL.git
cd ProyectoRL
```

Comprueba el commit:

```bash
git log --oneline -3
git status
```

Para experimentos, trabaja con el working tree limpio y anota el hash:

```bash
git rev-parse HEAD
```

---

## 3. Windows

### 3.1 Instalar Miniforge

Instala Miniforge3 para Windows desde el proyecto Miniforge/Conda-forge. Abre
**Miniforge Prompt** (no uses el Python global).

Inicializa Conda para PowerShell:

```powershell
conda init powershell
```

Cierra y vuelve a abrir la terminal.

### 3.2 Instalar Visual Studio Build Tools

CraftGround compila un módulo C++ la primera vez. Instala:

- **Visual Studio Build Tools** con la carga de trabajo
  **Desktop development with C++**.
- Windows 10/11 SDK.
- CMake se instala por Conda; no dependas del CMake que trae Visual Studio.

Si usas Visual Studio 18, el README del proyecto exige CMake 4.2 o superior.

### 3.3 Crear el entorno

Desde la raíz del repo:

```powershell
conda env create -f environment.yml
conda activate craftground-mc121
```

Si el entorno ya existe:

```powershell
conda env update -f environment.yml --prune
conda activate craftground-mc121
```

Si Conda no resuelve `glew`, `libpng` o `libzlib` en Windows, instala los que
falten con `conda install -c conda-forge ...` o revisa la sección de problemas
comunes.

### 3.4 Verificar Java y CMake

```powershell
python --version
java -version
javac -version
cmake --version
```

Debe verse:

- Python 3.11.x.
- Java 21.
- `javac` 21.
- CMake >= 4.2.

### 3.5 Instalar PyTorch y el proyecto

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[minecraft,training]"
```

`torch` se instala primero desde el índice CPU para evitar bajar una build CUDA
innecesaria. Después, `.[minecraft,training]` instala CraftGround,
Stable-Baselines3, TensorBoard, psutil y el paquete editable.

### 3.6 Verificar

```powershell
python scripts/preflight.py
python -m unittest discover -s tests -v
python -m fortress_rl.plan_experiments --check
```

Esperado: preflight OK, 79 tests OK, protocolo válido.

### 3.7 Notas de Windows

- Rutas largas:

  ```powershell
  git config --global core.longpaths true
  ```

- Añade exclusiones de antivirus para el repo, el entorno Conda y la caché de
  Minecraft/Gradle; si no, el primer build puede ser muy lento.
- Para ocultar la ventana de Minecraft en corridas largas, usa `--hide-window`.
- El audio está silenciado por defecto para evitar fallos de OpenAL; se puede
  activar con `--audio`.
- Si el primer arranque de CraftGround falla, revisa Visual Studio C++, CMake
  >= 4.2, JDK 21 y conexión a Internet.

---

## 4. Linux

### 4.1 Dependencias del sistema

En Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y build-essential xvfb libgl1 libglu1-mesa \
  libx11-6 libxext6 libxrender1
```

Si no tienes `sudo`, instala el compilador y las librerías por Conda o usa una
imagen/entorno que ya las tenga. `xvfb` solo es necesario para ejecución sin
pantalla.

### 4.2 Crear el entorno

Desde la raíz del repo:

```bash
conda env create -f environment.yml
conda activate craftground-mc121
```

Si ya existe:

```bash
conda env update -f environment.yml --prune
conda activate craftground-mc121
```

Si `conda activate` no funciona, ejecuta `conda init bash` y abre una terminal
nueva.

### 4.3 Verificar Java y CMake

```bash
python --version
java -version
javac -version
cmake --version
```

Requisitos:

- Python 3.11.
- Java 21 y `javac` 21.
- CMake >= 3.28.

### 4.4 Instalar PyTorch y el proyecto

```bash
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[minecraft,training]"
```

### 4.5 Verificar

```bash
python scripts/preflight.py
python -m unittest discover -s tests -v
python -m fortress_rl.plan_experiments --check
```

### 4.6 Ejecución con o sin pantalla

Con pantalla:

```bash
python -m fortress_rl.train_dqn --total-timesteps 64 --no-preview
```

Sin pantalla:

```bash
xvfb-run -a python -m fortress_rl.train_dqn --total-timesteps 64 \
  --no-preview --hide-window
```

Si `scripts/preflight.py` avisa que `DISPLAY` no está definido, usa
`xvfb-run -a` o exporta un `DISPLAY` válido.

El audio se silencia por defecto (`ALSOFT_DRIVERS=null`). Si quieres audio,
pasa `--audio` y asegúrate de tener OpenAL configurado.

---

## 5. Verificación común

### 5.1 Preflight

```bash
python scripts/preflight.py
```

Comprueba:

- Python >= 3.11.
- Paquetes: `craftground`, `gymnasium`, `numpy`, `psutil`,
  `stable-baselines3`, `tensorboard`, `torch`.
- `java` y `javac` 21.
- CMake con la versión mínima según el sistema.
- `DISPLAY` en Linux (aviso, no fallo).
- Puerto 8023 libre.
- Commit de Git y working tree limpio (aviso si hay cambios).

### 5.2 Tests

```bash
python -m unittest discover -s tests -v
```

Esperado: 79 tests OK (o más si el repo avanzó).

Si el paquete no está instalado en modo editable, usa:

```bash
# Linux/macOS
PYTHONPATH=src python -m unittest discover -s tests -v

# PowerShell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v

# cmd.exe
set PYTHONPATH=src && python -m unittest discover -s tests -v
```

### 5.3 Protocolo y planner

```bash
python -m fortress_rl.plan_experiments --check
python -m fortress_rl.plan_experiments --format shell \
  --output plans/experimentos.sh
```

### 5.4 Smoke real

Sigue la sección 3 de
[`docs/instrucciones_maquina_entrenamiento.md`](instrucciones_maquina_entrenamiento.md).
El smoke es obligatorio antes de lanzar el pilot de 20k o el primary de 200k.

---

## 6. Matriz de versiones

| Componente | Valor |
|---|---|
| Minecraft | Java 1.21.0 |
| CraftGround | 2.7.4 |
| Python | 3.11 |
| JDK | 21 |
| CMake Windows | >= 4.2 |
| CMake Linux | >= 3.28 |
| PyTorch | >= 2.0, CPU |
| Stable-Baselines3 | >= 2.4, < 3 |
| TensorBoard | >= 2.12 |
| psutil | >= 5.9 |
| Gymnasium | >= 1.0, < 2 |
| NumPy | >= 2.0 |

Las versiones exactas resueltas por Conda/pip pueden variar. Para los
experimentos, registra `python --version`, `pip freeze`, `java -version`,
`cmake --version` y el commit de Git en el reporte del run.

---

## 7. Problemas comunes

### `javac` no encontrado

Instalaste un JRE, no un JDK. Activa el entorno correcto o instala OpenJDK 21
completo:

```bash
conda install -c conda-forge openjdk=21
```

### Java no es 21

CraftGround para Minecraft 1.21 requiere JDK 21. Revisa:

```bash
which java
which javac
java -version
javac -version
```

### CMake demasiado antiguo

Windows necesita >= 4.2; Linux >= 3.28. Instala CMake dentro del entorno:

```bash
conda install -c conda-forge "cmake>=4.2"
```

### Falla la compilación C++ de CraftGround

- Windows: falta Visual Studio Build Tools con C++ y Windows SDK.
- Linux: falta `build-essential` o librerías X11/OpenGL.
- Revisa que CMake y JDK sean los del entorno activo.
- El primer arranque descarga y compila Minecraft; puede tardar varios minutos.

### Error de OpenAL/audio

Los runners silencian el audio por defecto. No pases `--audio` hasta confirmar
que OpenAL funciona en la máquina.

### Error de ventana/GLFW en Linux

Sin pantalla, usa:

```bash
xvfb-run -a python -m fortress_rl...
```

### Puerto 8023 ocupado

Linux:

```bash
ss -ltnp | grep 8023
```

Windows PowerShell:

```powershell
Get-NetTCPConnection -LocalPort 8023
```

Cierra el Minecraft/CraftGround anterior. No lances dos instancias en el mismo
puerto.

### El working tree está sucio

Para experimentos, haz commit o descarta los cambios antes de correr. El
preflight lo marca como advertencia.

---

## 8. Comandos de referencia

```bash
# Clonar
git clone git@github.com:Vicente-021/ProyectoRL.git
cd ProyectoRL

# Crear entorno
conda env create -f environment.yml
conda activate craftground-mc121

# Instalar Python
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[minecraft,training]"

# Verificar
python scripts/preflight.py
python -m unittest discover -s tests -v
python -m fortress_rl.plan_experiments --check

# Plan
python -m fortress_rl.plan_experiments --format shell \
  --output plans/experimentos.sh

# Resumen de runs
python -m fortress_rl.summarize_runs runs/ --aggregate \
  --output results/run_summary_aggregate.csv
```
