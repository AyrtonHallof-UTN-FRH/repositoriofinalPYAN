from matplotlib.pyplot import close, subplots
from numpy import atleast_1d, exp, linspace, linalg, zeros, array
from scipy.optimize import fsolve
import streamlit as st

#Se configura la página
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
- esquema: Esquema de diferencias finitas seleccionado (string)

  Parámetro de salida:
- udf: Perfil de velocidades calculado por diferencias finitas (array)
  """

  #Se inicializan la matriz de coeficientes y el vector del lado derecho
  matriz_a= zeros((n, n))
  vector_b= zeros(n)

  #Se establecen las condiciones de borde
  matriz_a[0, 0]= 1.0
  matriz_a[-1, -1]= 1.0
  vector_b[-1]= uinf

  #Se calculan los coeficientes según el esquema seleccionado
  if esquema == "Hacia Atras de 1er orden":
    a= (nu/(h**2)) - (vw/h)
    b= (-2*nu/(h**2)) + (vw/h)
    c= nu / (h**2)
  elif esquema == "Hacia Adelante de 1er orden":
    a= nu/(h**2)
    b= (-2*nu/(h**2)) - (vw/h)
    c= (nu/(h**2)) + (vw/h)
  elif esquema == "Centrado de 2do orden":
    a= (nu/(h**2)) - (vw/(2*h))
    b= -2*nu/(h**2)
    c= (nu/(h**2)) + (vw/(2*h))
  elif esquema == "Hacia Atras de 2do orden":
    a2= vw/(2*h)
    a1= (nu/(h**2)) - (2*vw/h)
    b= (-2*nu/(h**2)) + (3*vw/(2*h))
    c= nu/(h**2)
  else:
    return None

  #Se arma la matriz de coeficientes según el esquema seleccionado
  for i in range(1, n - 1):
    if esquema == "Hacia Atras de 2do orden":
      if i == 1:
        matriz_a[i, i - 1]= (nu/(h**2)) - (vw/h)
        matriz_a[i, i]= (-2*nu/(h**2)) + (vw/h)
        matriz_a[i, i + 1]= nu/(h**2)
      else:
        matriz_a[i, i - 2]= a2
        matriz_a[i, i - 1]= a1
        matriz_a[i, i]= b
        matriz_a[i, i + 1]= c
    else:
      matriz_a[i, i - 1]= a
      matriz_a[i, i]= b
      matriz_a[i, i + 1]= c

  #Se revisa el determinante de la matriz para confirmar que el sistema es resoluble
  if linalg.det(matriz_a)== 0:
    return None

  else:
    #Se resuelve el sistema de ecuaciones lineales
    udf= linalg.solve(matriz_a, vector_b)
    return udf


def integrar_rk4(sistema_edo, y, condiciones_iniciales, n, h):
  """Integra un sistema de ecuaciones diferenciales ordinarias de primer orden usando el método clásico de 
  Runge-Kutta de 4to orden.

  Parámetros de entrada:
- sistema_edo: Función que define el sistema de EDOs f(y_val, u) (callable)
- y: Coordenada y donde se evalúa la solución (array de numpy)
- condiciones_iniciales: Vector con las condiciones iniciales en y[0] (array)
- n: Número de nodos (int)
- h: Paso espacial (float)

  Parámetro de salida:
- u_sol: Matriz con la evolución de las variables de estado en cada nodo de y (array)
  """

  #Se calcula la cantidad de variables de estado del sistema
  u0= array(condiciones_iniciales, dtype=float)
  n_estados= len(u0)

  #Se inicializa la matriz para almacenar la solución: filas= estados, columnas= nodos de y
  u_sol= zeros((n_estados, n))
  u_sol[:, 0]= u0

  #Se realiza el bucle de integración paso a paso mediante RK4
  for i in range(n - 1):
    y_actual= y[i]
    u_actual= u_sol[:, i]

    #Se calculan los cuatro puntos de Runge-Kutta
    k1= array(sistema_edo(y_actual, u_actual), dtype=float)
    k2= array(sistema_edo(y_actual + 0.5*h, u_actual + 0.5*h*k1), dtype=float)
    k3= array(sistema_edo(y_actual + 0.5*h, u_actual + 0.5*h*k2), dtype=float)
    k4= array(sistema_edo(y_actual + h, u_actual + h*k3), dtype=float)

    #Se actualiza el vector de estado en el siguiente nodo
    u_sol[:, i + 1]= u_actual + (h/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4)

  return u_sol


def calcular_perfil_velocidades_mt(uinf, vw, nu, y, a_inicial, n, h):
  """Calcula el perfil de velocidades usando el método del tiro con integrar_rk4 y fsolve.

  Parámetros de entrada:
- uinf: Velocidad de la corriente libre (float)
- vw: Velocidad de succión (float)
- nu: Viscosidad cinemática (float)
- y: Coordenada y (array de numpy)
- a_inicial: Valor inicial estimado para la pendiente en y = y[0] (float)
- n: Número de nodos (int)
- h: Paso espacial (float)

  Parámetros de salida:
- umt: Perfil de velocidades calculado por el método del tiro (array)
- a0: Pendiente inicial óptima encontrada (float)
- historial_tiros: Lista de diccionarios con pendiente probada y error en cada llamada
  """
  #Se define el sistema de EDO en espacio de estados: u_estado[0]= u, u_estado[1]= du/dy
  sistema_edo= lambda y_val, u: [u[1], (-vw/nu)*u[1]]

  #Se inicializa la lista vacía en cada llamada para no mezclar corridas anteriores
  historial_tiros= []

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
    #La funcion atleast_1d se encarga de crear un array de al menos 1 elemento con el parametro de entrada 

    #Se establecen las condiciones iniciales para la integración: u(0)= 0, du/dy(0)= pendiente_valor
    condiciones_iniciales= [0.0, pendiente_valor]

    #Se integra la EDO usando Runge-Kutta de 4to orden (RK4)
    sol_y= integrar_rk4(sistema_edo,
        y,
        condiciones_iniciales,
        n,
        h)
    u_final= sol_y[0, -1]
    error= float(u_final - uinf)
    #Se convierte el error en una lista para evitar problemas con la funcion fsolve
    error=[error]
    
    #Se registra la pendiente probada y el valor obtenido en el historial de tiros
    historial_tiros.append({"tiro": len(historial_tiros) + 1,
        "valor obtenido": pendiente_valor})
    
    return error

  #fsolve busca la pendiente inicial que hace que el error sea nulo
  sol_raiz= fsolve(funcion_objetivo, float(a_inicial))
  a0= float(atleast_1d(sol_raiz)[0])

  #Se resuelve una ultima vez usando la pendiente encontrada
  sol_final_y= integrar_rk4(sistema_edo,
      y,
      [0.0, a0],
      n,
      h)
  umt= sol_final_y[0]

  return umt, a0, historial_tiros


def calcular_perfil_velocidades_analitico(uinf, vw, nu, y):
  """Calcula el perfil de velocidades analítico para la placa plana con succión.

  Parámetros de entrada:
- uinf: Velocidad de la corriente libre (float)
- vw: Velocidad de succión (float)
- nu: Viscosidad cinemática (float)
- y: Coordenada y (array)

  Parámetro de salida:
- uan: Perfil de velocidades analítico (array)
  """

  #Se calcula el perfil de velocidades analítico
  uan= uinf*(1.0 - exp(-(vw/nu)*y))
  return uan


def main():
  """Configura la barra lateral, ejecuta los cálculos y muestra las pestañas de la aplicación.
  """

  #Se configura el titulo y subtitulo de la aplicación
  st.title("Perfil de Velocidades en una Placa Plana con Succión")
  st.subheader("Cátedra de Programación y Análisis Numérico - UTN FRH")

  #Se configura la barra lateral con parámetros de entrada
  st.sidebar.header("Parámetros de cálculo")
  st.sidebar.subheader("Parámetros del flujo")

  #Se crea un input para la velocidad de la corriente libre, con un valor por defecto de 1 m/s
  uinf= st.sidebar.number_input("Velocidad de la corriente libre ($U_\\infty$) en m/s",
      value=1.0,
      min_value=0.00,
      max_value=100.00,
      format="%.3f")

  #Se crea un input para la velocidad de succión, con un valor por defecto de 0.1 m/s
  vw= st.sidebar.number_input("Velocidad de succión ($V_w$) en m/s",
      value=0.1,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")

  #Se crea un input para viscosidad absoluta se ingresa en 10^-5 Pa·s para facilitar la entrada de datos, 
  #luego se convierte a Pa·s
  mu= (st.sidebar.number_input("Viscosidad absoluta ($\\mu$) en $10^{-5}$ Pa·s",
      value=1.789,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")* 10**-5)

  #Se crea un input para la densidad, con valor por defecto igual al nivel del mar
  rho= st.sidebar.number_input("Densidad (ρ) en kg/m³",
      value=1.225,
      min_value=0.001,
      max_value=10.000,
      format="%.3f")

  #Se calcula la viscosidad cinemática
  nu= mu/rho

  st.sidebar.subheader("Parámetros de cálculo por diferencias finitas")
  #Se crea un slider que funciona como input de la cantidad de nodos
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

  #Se configura un boton para iniciar el cáculo
  if st.sidebar.button("Calcular Perfil de Velocidades"):
    #Se muestra un spinner mientras se resuelve el modelo numérico
    with st.spinner("Resolviendo modelo numérico..."):
      #Se calcula el limite de la malla seugun el limite teorico y el paso segun la cantidad de nodos
      delta_99= 5.0*(nu/vw)
      y_max= 2.0*delta_99
      y= linspace(0, y_max, n)
      h= y[1] - y[0]

      #Con las funciones creadas se calculan los perfiles de velocidades
      udf= calcular_perfil_velocidades_df(uinf, vw, nu, n, h, esquema)
      umt, a0, historial_tiros = calcular_perfil_velocidades_mt(uinf, vw, nu, y, a_inicial, n, h)
      uan = calcular_perfil_velocidades_analitico(uinf, vw, nu, y)

    #Se guardan los resultados en session_state
    if udf is None:
      #Se muestra un mensaje de error si el sistema de ecuaciones no es resoluble
      st.error("Error al resolver el sistema de ecuaciones. Verifica los parámetros ingresados.")
    else:
      #Se guardan los resultados en session_state para poder acceder a ellos desde las pestañas
      st.session_state.y= y
      st.session_state.udf= udf
      st.session_state.umt= umt
      st.session_state.uan= uan
      st.session_state.a0= a0
      st.session_state.historial_tiros= historial_tiros
      st.session_state.a_inicial_usado= a_inicial
      st.session_state.calculado= True
      #Se muestra un mensaje de éxito en la barra lateral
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
      #Se configuran las checkboxes para seleccionar qué curvas mostrar
      st.markdown("Selecciona qué curvas deseas visualizar:")
      col1, col2, col3 = st.columns(3)
      with col1:
        ver_df= st.checkbox("Diferencias Finitas", value=True, key="chk_df")
      with col2:
        ver_sm= st.checkbox("Método del Tiro", value=True, key="chk_sm")
      with col3:
        ver_an= st.checkbox("Solución Analítica", value=True, key="chk_an")

      #Se presentan los gráficos según las opciones seleccionadas
      if not (ver_df or ver_sm or ver_an):
        #Si no hay ningun checkbox seleccionado se muestra un aviso
        st.warning("Marca al menos una casilla para mostrar el gráfico.")
      else:
        fig, ax= subplots(figsize=(8, 5))

        #Se muestran los gráficos de acuerdo a las chackboxes marcadas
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
      #se configuran las columnas de la tabla con sus etiquetas
      col1, col2= st.columns(2)
      with col1:
        st.metric("Valor original (pendiente inicial)", f"{st.session_state.a_inicial_usado:.4f}")
      with col2:
        st.metric("Cantidad de iteraciones", len(historial))

      if historial:
        #Si hay un valor guardado en el historial se muestra el valor obtenido
        st.markdown("**Valor obtenido por iteración:**")
        st.dataframe(historial, use_container_width=True, hide_index=True)
    else:
      #Se muestra un mensaje de información si aún no se han calculado los resultados
      st.info("Aún no hay resultados calculados.")

#Se ejecuta la función principal
if __name__== "__main__":
  main()