# Santiago Medrano NC 0103
Actualmente estoy trabajando en un problema de visión artificial que involucra la clasificación de imágenes faciales.
Eso generalmente significa tener que aplicar Deep Learning, por lo que se requiere una etapa de preprocesamiento 
especial antes de inyectar las imágenes a nuestra red neuronal.

## 1. imagene original: Usaremos la función imread()para cargar una imagen, especificando la ruta del archivo y el modo. Este segundo parámetro es importante para ejecutar conversiones básicas a nivel de canal y profundidad.
![alt text](image.png)
## 2. Canal verde: Nuestra imagen en color contiene información en 3 canales : azul, verde y rojo (en este orden dentro de OpenCV).
![alt text](image-1.png)
## 3. Gris:  Para obtener la imagen en escala de grises tan sólo tenemos que especificarlo en la función de carga, indicando el valor adecuado como segundo parámetro
![alt text](image-2.png)
## 4. Deteccion: Muchas veces no tendremos una imagen frontal y clara de la cara de una persona.
![alt text](image-6.png)
## 5. Alineado: Podemos poner recta una imagen de una cara una vez que hayamos detectado los ojos, simplemente calculando el ángulo entre ambos
![alt text](image-3.png)
## 6. Recorte: ¡Voilà! la cara quedó aislada y casi lista para nuestra red neuronal :)
![alt text](image-4.png)
## 7. Redimensionada: Las redes neuronales necesitan que todas las imágenes de entrada tengan la misma forma y tamaño, ya que la GPU aplicará la misma instrucción a un lote de imágenes al mismo tiempo para lograr ser súper rápida.
![alt text](image-5.png)
## 8. Normalizacion: Podemos utilizar la función normalize() para aplicar una normalización visual con el fin de corregir imágenes demasiado oscuras o excesivamente claras
![alt text](image-7.png)