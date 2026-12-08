from matplotlib.pyplot import close, subplots
from numpy import atleast_1d, exp, linspace, linalg, zeros
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import streamlit as st

# Configuración de la página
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
  #Inicialización de la matriz de coeficientes y el vector del lado derecho
  matriz_a= zeros((n, n))
  vector_b= zeros(n)

  #Condiciones de frontera
  matriz_a[0, 0]= 1.0
  matriz_a[-1, -1]= 1.0
  vector_b[-1]= uinf

  # Cálculo de los coeficientes según el esquema seleccionado
  if esquema == "Hacia Atras de 1er orden":
    a= (nu / h**2) - (vw / h)
    b= (-2 * nu / h**2) + (vw / h)
    c= nu / h**2
  elif esquema == "Hacia Adelante de 1er orden":
    a= nu / h**2
    b= (-2 * nu / h**2) - (vw / h)
    c= (nu / h**2) + (vw / h)
  elif esquema == "Centrado de 2do orden":
    a= (nu / h**2) - (vw / (2 * h))
    b= -2 * nu / h**2
    c= (nu / h**2) + (vw / (2 * h))
  elif esquema == "Hacia Atras de 2do orden":
    a1= (nu / h**2) - (2 * vw / h)
    b_2= (-2 * nu / h**2) + (3 * vw / (2 * h))
    c= nu / h**2
    a2= vw / (2 * h)
  else:
    return None

  #Armado de la matriz de coeficientes según el esquema seleccionado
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

  # Revision del determinante de la matriz para confirmar que el sistema es resoluble
  if linalg.det(matriz_a)== 0:
    return None

  else:
    #Resolución del sistema de ecuaciones lineales
    udf = linalg.solve(matriz_a, vector_b)
    return udf


def calcular_perfil_velocidades_mt(uinf, vw, nu, y, a_inicial):
  """Calcula el perfil de velocidades usando el método del tiro con solve_ivp y fsolve.

  Parámetros de entrada:
  - uinf: Velocidad de la corriente libre (float)
  - vw: Velocidad de succión (float)
  - nu: Viscosidad cinemática (float)
  - y: Coordenada y (array de numpy)
  - a_inicial: Valor inicial estimado para la pendiente en y = y[0] (float)

  Parámetros de salida:
  - umt: Perfil de velocidades calculado por el método del tiro (array)
  - a0: Pendiente inicial óptima encontrada (float)
  - historial_tiros: Lista de diccionarios con pendiente probada y error en cada llamada
  """
  #Sistema de EDO en espacio de estados: u_state[0] = u, u_state[1] = du/dy
  sistema_edo= lambda y_val, u: [u[1], (-vw / nu) * u[1]]

  #Lista vacía en cada llamada para no mezclar corridas anteriores
  historial_tiros= []

  #Función objetivo: prueba una pendiente, integra la EDO y registra el error
  def funcion_objetivo(pendiente_prueba):
    """Calcula el error entre la velocidad final obtenida y la velocidad de la corriente libre
    para una pendiente inicial dada. Registra la pendiente probada y el error en el historial de tiros.

    Parámetro de entrada:
  - pendiente_prueba: Pendiente inicial a probar (float)

    Parámetro de salida:
  - error: Diferencia entre la velocidad final obtenida y la velocidad de la corriente libre (float)
    """

    #Se obtiene el valor como float para evitar problemas de tipo de datos
    pendiente_valor= float(atleast_1d(pendiente_prueba)[0])

    #Condiciones iniciales para la integración: u(y[0]) = 0, du/dy(y[0]) = pendiente_valor
    condiciones_iniciales= [0.0, pendiente_valor]

    #Integración de la EDO usando solve_ivp
    sol= solve_ivp(sistema_edo,
        [y[0], y[-1]],
        condiciones_iniciales,
        t_eval=y,
        method="RK45")
    u_final= sol.y[0, -1]
    error= float(u_final - uinf)
    error=[error]

    #Se registra la pendiente probada y el valor obtenido en el historial de tiros
    historial_tiros.append({"tiro": len(historial_tiros) + 1,
        "valor obtenido": pendiente_valor})
    
    return error

  # fsolve busca la pendiente inicial que hace que el error sea nulo
  sol_raiz = fsolve(funcion_objetivo, float(a_inicial))
  a0 = float(atleast_1d(sol_raiz)[0])

  # Solucion final usando la pendiente encontrada
  sol_final= solve_ivp(
      sistema_edo,
      [y[0], y[-1]],
      [0.0, a0],
      t_eval=y,
      method="RK45")
  umt= sol_final.y[0]

  return umt, a0, historial_tiros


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

  #Se calcula el perfil de velocidades analítico
  uan= uinf * (1.0 - exp(-(vw / nu) * y))
  return uan


def main():
  """Configura la barra lateral, ejecuta los cálculos y muestra las pestañas de la aplicación.
  """

  #Titulo y subtitulo de la aplicación
  st.title("Perfil de Velocidades en una Placa Plana con Succión")
  st.subheader("Cátedra de Programación y Análisis Numérico - UTN FRH")

  #Barra lateral con parámetros de entrada
  st.sidebar.header("Parámetros de cálculo")
  st.sidebar.subheader("Parámetros del flujo")

  #Ingreso de la velocidad de la corriente libre, con un valor por defecto de 1 m/s
  uinf= st.sidebar.number_input(
      "Velocidad de la corriente libre ($U_\\infty$) en m/s",
      value=1.0,
      min_value=0.00,
      max_value=100.00,
      format="%.3f")

  #Ingreso de la velocidad de succión, con un valor por defecto de 0.1 m/s
  vw= st.sidebar.number_input("Velocidad de succión ($V_w$) en m/s",
      value=0.1,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")

  #el parametro  de viscosidad absoluta se ingresa en 10^-5 Pa·s para facilitar la entrada de datos, luego se convierte a Pa·s
  mu= (st.sidebar.number_input("Viscosidad absoluta ($\\mu$) en $10^{-5}$ Pa·s",
          value=1.789,
          min_value=0.001,
          max_value=10.000,
          format="%.3f")* 10**-5)

  #Ingreso de la densidad, con valor por defecto igual al nivel del mar
  rho= st.sidebar.number_input("Densidad (ρ) en kg/m³",
      value=1.225,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")

  #Se calcula la viscosidad cinemática
  nu= mu / rho

  st.sidebar.subheader("Parámetros de cálculo por diferencias finitas")
  #cantidad de nodos
  n= st.sidebar.slider("Número de nodos", value=100, min_value=10, max_value=1000, step=10)

  #Se agrega un selectbox para que el usuario pueda elegir el esquema de diferencias finitas a utilizar
  esquema= st.sidebar.selectbox("Esquema de diferencias finitas",
      ["Hacia Atras de 1er orden",
          "Hacia Adelante de 1er orden",
          "Centrado de 2do orden",
          "Hacia Atras de 2do orden"])
  
  #Se agrega un número de entrada para que el usuario pueda ingresar el valor inicial de la pendiente para el método del tiro
  st.sidebar.subheader("Parámetros de cálculo por Shooting Method")
  a_inicial= st.sidebar.number_input(
      "Valor inicial de a",
      value=float(uinf * abs(vw) / nu),
      min_value=0.000,
      format="%.3f")

  #Ejecución del cálculo
  if st.sidebar.button("Calcular Perfil de Velocidades"):
    #Se muestra un spinner mientras se resuelve el modelo numérico
    with st.spinner("Resolviendo modelo numérico..."):
      #Se calcula el limite de la malla seugun el limite teorico y el paso segun la cantidad de nodos
      delta_99= 5.0 * (nu / vw)
      y_max= 2.0 * delta_99
      y= linspace(0, y_max, n)
      h= y[1] - y[0]

      #Con las funciones creadas se calculan los perfiles de velocidades
      udf= calcular_perfil_velocidades_df(uinf, vw, nu, n, h, esquema)
      umt, a0, historial_tiros = calcular_perfil_velocidades_mt(uinf, vw, nu, y, a_inicial)
      uan = calcular_perfil_velocidades_analitico(uinf, vw, nu, y)

    #Se guardan los resultados en session_state
    if udf is None:
      #Se muestra un mensaje de error si el sistema de ecuaciones no es resoluble
      st.error("Error al resolver el sistema de ecuaciones. Verifica los parámetros ingresados.")
    else:
      st.session_state.y= y
      st.session_state.udf= udf
      st.session_state.umt= umt
      st.session_state.uan= uan
      st.session_state.a0= a0
      st.session_state.historial_tiros= historial_tiros
      st.session_state.a_inicial_usado= a_inicial
      st.session_state.calculado= True
      st.sidebar.success("¡Cálculo finalizado con éxito!")

  #Se configuran las pestañas
  tab1, tab2, tab3= st.tabs(["Introducción", "Gráficos", "Iteraciones del Método de Tiro"])

  #Se configura la pestaña de introducción
  with tab1:
    st.markdown("En esta aplicación se puede obtener el perfil de velocidades sobre una placa plana con succión")
    st.markdown("que viene determinado por la siguiente ecuación diferencial:")
    st.latex(r"V_w \frac{du}{dy} + \nu \frac{d^2u}{dy^2} = 0")
    st.markdown("La ecuación se resuelve aplicando un esquema de diferencias finitas y aplicando el método del tiro.")
    st.markdown("Los resultados numéricos se comparan con la solución analítica de la ecuación diferencial.")

  #Se configura la pestaña de gráficos
  with tab2:
    if st.session_state.get("calculado"):
      #Configuración de checkboxes para seleccionar qué curvas mostrar
      st.markdown("Selecciona qué curvas deseas visualizar:")
      col1, col2, col3 = st.columns(3)
      with col1:
        ver_df= st.checkbox("Diferencias Finitas", value=True, key="chk_df")
      with col2:
        ver_sm= st.checkbox("Método del Tiro", value=True, key="chk_sm")
      with col3:
        ver_an= st.checkbox("Solución Analítica", value=True, key="chk_an")

      # Presentación de los gráficos según las opciones seleccionadas
      if not (ver_df or ver_sm or ver_an):
        st.warning("Marca al menos una casilla para mostrar el gráfico.")
      else:
        fig, ax= subplots(figsize=(8, 5))

        if ver_df:
          ax.plot(st.session_state.udf,
              st.session_state.y,
              "b-o",
              label="Diferencias Finitas")
        if ver_sm:
          ax.plot(st.session_state.umt,
              st.session_state.y,
              "g-s",
              label="Método del Tiro")
        if ver_an:
          ax.plot(st.session_state.uan,
              st.session_state.y,
              "r--",
              label="Solución Analítica")

        #Se configuran los ejes y leyendas
        ax.set_xlabel("Velocidad $u$ [m/s]")
        ax.set_ylabel("Coordenada $y$ [m]")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        close(fig)

    else:
      #Se muestra un mensaje de información si aún no se han calculado los resultados
      st.info("Ajusta los parámetros en la barra lateral y pulsa 'Calcular Perfil de Velocidades'.")

  #Se configura la pestaña de iteraciones del método del tiro
  with tab3:
    if st.session_state.get("calculado"):
      #Se obtiene el historial de tiros desde session_state y se muestran los resultados en una tabla
      historial= st.session_state.get("historial_tiros", [])
      col1, col2= st.columns(2)
      with col1:
        st.metric("Valor original (pendiente inicial)", f"{st.session_state.a_inicial_usado:.4f}")
      with col2:
        st.metric("Cantidad de iteraciones", len(historial))

      if historial:
        st.markdown("**Valor obtenido por iteración:**")
        st.dataframe(historial, use_container_width=True, hide_index=True)
    else:
      #Se muestra un mensaje de información si aún no se han calculado los resultados
      st.info("Aún no hay resultados calculados.")

#Se ejecuta la función principal
if __name__== "__main__":
  main()