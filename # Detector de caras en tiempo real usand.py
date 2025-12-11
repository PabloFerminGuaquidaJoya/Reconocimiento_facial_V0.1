import cv2
import sys
import os
import json
from datetime import datetime

def detectar_y_guardar_caras():
    """
    Detecta caras en tiempo real usando la webcam y permite guardarlas con ID único.
    Controles:
    - Presiona 'q' para salir
    - Presiona 'c' para capturar y guardar el rostro detectado
    - Presiona 's' para guardar todos los rostros visibles
    """
    
    # Crear carpeta para guardar los rostros si no existe
    carpeta_rostros = "rostros_capturados"
    if not os.path.exists(carpeta_rostros):
        os.makedirs(carpeta_rostros)
        print(f"Carpeta '{carpeta_rostros}' creada")
    
    # Archivo para almacenar el registro de IDs
    archivo_registro = os.path.join(carpeta_rostros, "registro_rostros.json")
    
    # Cargar o inicializar el registro de rostros
    if os.path.exists(archivo_registro):
        with open(archivo_registro, 'r') as f:
            registro = json.load(f)
            proximo_id = registro.get('proximo_id', 1)
            historial = registro.get('historial', [])
    else:
        proximo_id = 1
        historial = []
    
    # Cargar el clasificador de caras pre-entrenado de OpenCV
    clasificador_caras = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Verificar que el clasificador se cargó correctamente
    if clasificador_caras.empty():
        print("Error: No se pudo cargar el clasificador de caras")
        sys.exit(1)
    
    # Inicializar la webcam (0 es la cámara por defecto)
    camara = cv2.VideoCapture(0)
    
    # Verificar que la cámara se abrió correctamente
    if not camara.isOpened():
        print("Error: No se pudo acceder a la webcam")
        sys.exit(1)
    
    capturas_sesion = 0
    
    print("=" * 60)
    print("Detector y Capturador de Rostros con ID Único")
    print("=" * 60)
    print("CONTROLES:")
    print("  'C' - Capturar el primer rostro detectado")
    print("  'S' - Guardar todos los rostros visibles")
    print("  'Q' - Salir del programa")
    print("=" * 60)
    print(f"Próximo ID disponible: {proximo_id}")
    print(f"Total de rostros registrados: {len(historial)}")
    print("=" * 60)
    
    def guardar_rostro_con_id(frame_rostro, id_rostro):
        """Guarda un rostro con su ID único y actualiza el registro"""
        nonlocal proximo_id, historial, capturas_sesion
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        nombre_archivo = f"rostro_ID{id_rostro:05d}_{timestamp}.jpg"
        ruta_completa = os.path.join(carpeta_rostros, nombre_archivo)
        
        # Guardar la imagen
        cv2.imwrite(ruta_completa, frame_rostro)
        
        # Registrar en el historial
        info_rostro = {
            'id': id_rostro,
            'archivo': nombre_archivo,
            'fecha': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'timestamp': timestamp
        }
        historial.append(info_rostro)
        
        # Actualizar el registro JSON
        registro = {
            'proximo_id': proximo_id,
            'historial': historial
        }
        with open(archivo_registro, 'w') as f:
            json.dump(registro, f, indent=2)
        
        capturas_sesion += 1
        return nombre_archivo
    
    while True:
        # Capturar frame por frame
        ret, frame = camara.read()
        
        if not ret:
            print("Error: No se pudo leer el frame de la cámara")
            break
        
        # Convertir a escala de grises (mejora el rendimiento)
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detectar caras en la imagen
        caras = clasificador_caras.detectMultiScale(
            gris,
            scaleFactor=1.07,
            minNeighbors=12,
            minSize=(30, 30)
        )
        
        # Dibujar rectángulos alrededor de las caras detectadas
        for i, (x, y, w, h) in enumerate(caras):
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                frame, 
                f'Rostro {i+1} (Siguiente ID: {proximo_id + i})', 
                (x, y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (0, 255, 0), 
                2
            )
        
        # Mostrar información en pantalla
        cv2.putText(
            frame,
            f'Rostros detectados: {len(caras)}',
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )
        
        cv2.putText(
            frame,
            f'Proximo ID: {proximo_id}',
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )
        
        cv2.putText(
            frame,
            f'Capturas en sesion: {capturas_sesion}',
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )
        
        cv2.putText(
            frame,
            f'Total registrados: {len(historial)}',
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )
        
        cv2.putText(
            frame,
            'C: Capturar | S: Guardar Todos | Q: Salir',
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        
        # Mostrar el frame con las detecciones
        cv2.imshow('Detector de Rostros con ID Unico', frame)
        
        # Capturar teclas
        tecla = cv2.waitKey(1) & 0xFF
        
        # Salir si se presiona 'q'
        if tecla == ord('q'):
            break
        
        # Capturar primer rostro si se presiona 'c'
        elif tecla == ord('c') and len(caras) > 0:
            x, y, w, h = caras[0]
            rostro = frame[y:y+h, x:x+w]
            
            nombre_archivo = guardar_rostro_con_id(rostro, proximo_id)
            print(f"✓ Rostro guardado con ID: {proximo_id:05d} → {nombre_archivo}")
            proximo_id += 1
        
        # Guardar todos los rostros si se presiona 's'
        elif tecla == ord('s') and len(caras) > 0:
            print(f"→ Guardando {len(caras)} rostro(s)...")
            
            for i, (x, y, w, h) in enumerate(caras):
                rostro = frame[y:y+h, x:x+w]
                id_actual = proximo_id + i
                nombre_archivo = guardar_rostro_con_id(rostro, id_actual)
                print(f"✓ Rostro {i+1} guardado con ID: {id_actual:05d} → {nombre_archivo}")
            
            proximo_id += len(caras)
            print(f"→ Total: {len(caras)} rostros guardados")
    
    # Liberar recursos
    camara.release()
    cv2.destroyAllWindows()
    print("=" * 60)
    print(f"Detector finalizado.")
    print(f"Capturas en esta sesión: {capturas_sesion}")
    print(f"Total de rostros registrados: {len(historial)}")
    print(f"Próximo ID disponible: {proximo_id}")
    print(f"Los rostros se guardaron en: {carpeta_rostros}")
    print(f"Registro completo en: {archivo_registro}")
    print("=" * 60)

if __name__ == "__main__":
    try:
        detectar_y_guardar_caras()
    except KeyboardInterrupt:
        print("\nPrograma interrumpido por el usuario")
    except Exception as e:
        print(f"Error inesperado: {e}")