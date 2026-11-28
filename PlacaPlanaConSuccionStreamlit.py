from matplotlib.pyplot import subplots
from numpy import exp, linspace, linalg, zeros
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import streamlit as st

# Configuración de la página (siempre después de los imports y antes de componentes de Streamlit)
st.set_page_config(page_title="Perfil de Velocidades en una Placa Plana con Succión",
    page_icon="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRu2sPXRj36pdDHWK1TJnDaue0U9xoFdndBu96NytyEJashdtadUzgV-4Wd&s=10",
    layout="wide",
    initial_sidebar_state="expanded")


def calcular_perfil_velocidades_df(uinf, vw, nu, n, h, esquema):
  """Calcula el perfil de velocidades de la placa plana con succión utilizando

  el esquema de diferencias finitas seleccionado por el usuario.
  Devuelve el perfil de velocidades resultante.

  Parámetros de entrada:
- uinf: Velocidad de la corriente libre (float)
- vw: Velocidad de succión (float)
- nu: Viscosidad cinemática (float)
- n: Número de nodos (int)
- h: Paso espacial (float)
- esquema: Esquema de diferencias finitas seleccionado (str)

  Parámetro de salida:
- udf: Perfil de velocidades calculado por diferencias finitas (array)
  """
  matriz_a = zeros((n, n))
  vector_b = zeros(n)

  matriz_a[0, 0] = 1.0
  matriz_a[-1, -1] = 1.0
  vector_b[-1] = uinf

  if esquema == "Hacia Atras de 1er orden":
    a = (nu / h**2) - (vw / h)
    b = (-2 * nu / h**2) + (vw / h)
    c = nu / h**2
  elif esquema == "Hacia Adelante de 1er orden":
    a = nu / h**2
    b = (-2 * nu / h**2) - (vw / h)
    c = (nu / h**2) + (vw / h)
  elif esquema == "Centrado de 2do orden":
    a = (nu / h**2) - (vw / (2 * h))
    b = -2 * nu / h**2
    c = (nu / h**2) + (vw / (2 * h))
  elif esquema == "Hacia Atras de 2do orden":
    a1 = (nu / h**2) - (2 * vw / h)
    b_2 = (-2 * nu / h**2) + (3 * vw / (2 * h))
    c = nu / h**2
    a2 = vw / (2 * h)
  else:
    st.error("Esquema de diferencias finitas no implementado.")
    return None

  for i in range(1, n - 1):
    if esquema == "Hacia Atras de 2do orden":
      if i == 1:
        matriz_a[i, i - 1] = (nu / h**2) - (vw / h)
        matriz_a[i, i] = (-2 * nu / h**2) + (vw / h)
        matriz_a[i, i + 1] = nu / h**2
      else:
        matriz_a[i, i - 2] = a2
        matriz_a[i, i - 1] = a1
        matriz_a[i, i] = b_2
        matriz_a[i, i + 1] = c
    else:
      matriz_a[i, i - 1] = a
      matriz_a[i, i] = b
      matriz_a[i, i + 1] = c

  udf = linalg.solve(matriz_a, vector_b)
  return udf


def objetivo_tiro(a0, ec_diferencial, y, uinf):
  """Evalúa la diferencia entre la velocidad final integrada y uinf para el método del tiro.

  Parámetros de entrada:
- a0: Pendiente inicial (array o secuencia de un elemento)
- ec_diferencial: Función que define el sistema de EDOs
- y: Coordenada espacial y (array)
- uinf: Velocidad de la corriente libre (float)

  Parámetro de salida:
- error: Diferencia entre la velocidad final y uinf (lista con un elemento)
  """
  pendiente = float(a0[0])
  u0 = [0.0, pendiente]

  sol = solve_ivp(ec_diferencial,
      [y[0], y[-1]],
      u0,
      t_eval=y,
      method="RK45")

  u_final = sol.y[0, -1]
  error = u_final - uinf
  return [error]


def calcular_perfil_velocidades_sm(uinf, vw, nu, y, a_inicial):
  """Calcula el perfil de velocidades utilizando el Método del Tiro (Shooting Method).

  Parámetros de entrada:
- uinf: Velocidad de la corriente libre (float)
- vw: Velocidad de succión (float)
- nu: Viscosidad cinemática (float)
- y: Coordenada y (array de numpy)
- a_inicial: Valor inicial estimado para la pendiente (float)

  Parámetros de salida:
- usm: Perfil de velocidades obtenido por el método del tiro (array)
- z_optimo: Pendiente óptima encontrada en y = 0 (float)
  """
  #Reescritura en espacio de estados
  ec_diferencial = lambda y_val, u: [u[1], (-vw / nu) * u[1]]

  #Definición de la función objetivo para fsolve
  funcion_objetivo = lambda pendiente_vec: objetivo_tiro(pendiente_vec, ec_diferencial, y, uinf)

  #Función fsolve para encontrar la pendiente óptima
  z_optimo = float(fsolve(funcion_objetivo, [a_inicial])[0])
  u0_optimo = [0.0, z_optimo]

  #Resolución de la ecuación diferencial con la pendiente óptima encontrada
  sol_final = solve_ivp(ec_diferencial,
      [y[0], y[-1]],
      u0_optimo,
      t_eval=y,
      method="RK45")
  usm = sol_final.y[0]

  return usm, z_optimo


def calcular_perfil_velocidades_analitico(uinf, vw, nu, y):
  """Calcula el perfil de velocidades analítico para la placa plana con succión.

  Parámetros de entrada:
- uinf: Velocidad de la corriente libre (float)
- vw: Velocidad de succión (float)
- nu: Viscosidad cinemática (float)
- y: Coordenada y (array de numpy)

  Parámetro de salida:
- uan: Perfil de velocidades analítico (array)
  """
  uan = uinf * (1.0 - exp(-(vw / nu) * y))
  return uan


def main():
  """Configura la barra lateral, ejecuta los cálculos y muestra las pestañas de la aplicación."""
  st.title("Perfil de Velocidades en una Placa Plana con Succión")
  st.subheader("Cátedra de Programación y Análisis Numérico - UTN FRH")

  # Barra lateral con parámetros de entrada
  st.sidebar.header("Parámetros de cálculo")
  st.sidebar.subheader("Parámetros del flujo")
  uinf = st.sidebar.number_input(
      "Velocidad de la corriente libre ($U_\\infty$) en m/s",
      value=1.0,
      min_value=0.00,
      max_value=100.00,
      format="%.3f")
  
  vw = st.sidebar.number_input("Velocidad de succión ($V_w$) en m/s",
      value=0.1,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")
  
  mu = (st.sidebar.number_input("Viscosidad absoluta ($\\mu$) en $10^{-5}$ Pa·s",
          value=1.789,
          min_value=0.001,
          max_value=10.000,
          format="%.3f")* 10**-5)
  
  rho = st.sidebar.number_input("Densidad (ρ) en kg/m³",
      value=1.225,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")
  
  nu = mu / rho

  st.sidebar.subheader("Parámetros de cálculo por diferencias finitas")
  n = st.sidebar.slider("Número de nodos", value=100, min_value=10, max_value=1000, step=10)

  esquema = st.sidebar.selectbox("Esquema de diferencias finitas",
      ["Hacia Atras de 1er orden",
          "Hacia Adelante de 1er orden",
          "Centrado de 2do orden",
          "Hacia Atras de 2do orden"])

  st.sidebar.subheader("Parámetros de cálculo por Shooting Method")
  a_inicial = st.sidebar.number_input(
      "Valor inicial de a",
      value=float(uinf * abs(vw) / nu),
      min_value=0.000,
      format="%.3f")

  # Ejecución del cálculo
  if st.sidebar.button("Calcular Perfil de Velocidades"):
    with st.spinner("Resolviendo modelo numérico..."):
      delta_99 = 5.0 * (nu / vw)
      y_max = 2.0 * delta_99
      y = linspace(0, y_max, n)
      h = y[1] - y[0]

      udf = calcular_perfil_velocidades_df(uinf, vw, nu, n, h, esquema)
      usm, z_optimo = calcular_perfil_velocidades_sm(uinf, vw, nu, y, a_inicial)
      uan = calcular_perfil_velocidades_analitico(uinf, vw, nu, y)

    # Guardado de resultados en session_state
      if udf is not None:
        st.session_state.y = y
        st.session_state.udf = udf
        st.session_state.usm = usm
        st.session_state.uan = uan
        st.session_state.z_optimo = z_optimo
        st.session_state.a_inicial_usado = a_inicial
        st.session_state.esquema_usado = esquema
        st.session_state.calculado = True
        st.sidebar.success("¡Cálculo finalizado con éxito!")

  # Pestañas
  tab1, tab2, tab3 = st.tabs(["Introducción", "Gráficos", "Iteraciones del Método de Tiro"])

  # Configuracion de pestaña de introduccion
  with tab1:
    st.markdown("En esta aplicación se puede obtener el perfil de velocidades sobre una placa plana con succión")
    st.markdown("que viene determinado por la siguiente ecuación diferencial:")
    st.latex(r"V_w \frac{du}{dy} + \nu \frac{d^2u}{dy^2} = 0")
    st.markdown("La ecuación se resuelve aplicando un esquema de diferencias finitas y/o aplicando el método del tiro (*shooting method*).")
    st.markdown("Los resultados numéricos se comparan con la solución analítica de la ecuación diferencial.")

  # Configuracion de pestaña de graficos
  with tab2:
    if st.session_state.get("calculado"):
      #Configuración de chackboxes para seleccionar qué curvas mostrar
      st.markdown("Selecciona qué curvas deseas visualizar:")
      col1, col2, col3 = st.columns(3)
      with col1:
        ver_df = st.checkbox("Diferencias Finitas", value=True, key="chk_df")
      with col2:
        ver_sm = st.checkbox("Método del Tiro", value=True, key="chk_sm")
      with col3:
        ver_an = st.checkbox("Solución Analítica", value=True, key="chk_an")

      #Presentación de los gráficos según las opciones seleccionadas
      if not (ver_df or ver_sm or ver_an):
        st.warning("Marca al menos una casilla para mostrar el gráfico.")
      else:
        fig, ax = subplots(figsize=(8, 5))

        if ver_df:
          ax.plot(st.session_state.udf,
              st.session_state.y,
              "b-o",
              label="Diferencias Finitas")
        if ver_sm:
          ax.plot(st.session_state.usm,
              st.session_state.y,
              "g-s",
              label="Método del Tiro")
        if ver_an:
          ax.plot(st.session_state.uan,
              st.session_state.y,
              "r--",
              label="Solución Analítica")

        # Configuración de los ejes y leyenda
        ax.set_xlabel("Velocidad $u$ [m/s]")
        ax.set_ylabel("Coordenada $y$ [m]")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
    else:
      st.info(
          "Ajusta los parámetros en la barra lateral y pulsa 'Calcular Perfil de Velocidades'.")

  # Configuracion de pestaña de iteraciones del metodo del tiro
  with tab3:
    if st.session_state.get("calculado"):
      st.write("El método del tiro encontró la pendiente óptima para la condición de contorno en y=0.")
      st.write(f"Pendiente inicial estimada: {st.session_state.a_inicial_usado:.3f}")
      st.write(f"Pendiente óptima encontrada: {st.session_state.z_optimo:.3f}")
    else:
      st.info("Aún no hay resultados calculados.")


if __name__ == "__main__":
  main()