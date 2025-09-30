// AR - 2025-2026
// S. Mavromatis
// Sequelette 3D

// === INCLUSIONS DE BIBLIOTHÈQUES ===
#include <opencv2/opencv.hpp>  // OpenCV pour traitement d'images et vision par ordinateur
#include <GL/glew.h>           // GLEW (OpenGL Extension Wrangler) pour extensions OpenGL
#include <GLFW/glfw3.h>        // GLFW pour gestion fenêtres et contexte OpenGL
#include <glm/glm.hpp>         // GLM (OpenGL Mathematics) pour calculs matriciels
#include <glm/gtc/matrix_transform.hpp>  // GLM transformations matricielles
#include <glm/gtc/type_ptr.hpp>          // GLM conversion pointeurs

#include <vector>              // Conteneur STL pour tableaux dynamiques
#include <string>              // Chaînes de caractères
#include <iostream>             // Entrée/sortie standard
#include <stdexcept>           // Exceptions standard
#include <algorithm>           // std::max pour calculs de maximum

// === VARIABLES GLOBALES AR (AUGMENTED REALITY) ===
// -------------------- AR : Données/calibration --------------------
cv::Mat cameraMatrix, distCoeffs; // cameraMatrix: matrice intrinsèque caméra (fx, fy, cx, cy)
                                  // distCoeffs: coefficients de distortion (k1, k2, p1, p2, k3)
cv::Mat rvec, tvec; // rvec: vecteur rotation (3x1) en représentation Rodrigues
                    // tvec: vecteur translation (3x1) en coordonnées caméra

// === SHADERS OPENGL ===
// -------------------- GL : shaders  ------------------------
// SHADER VERTEX POUR FOND (BACKGROUND)
static const char* BG_VS = R"(#version 330 core
layout (location = 0) in vec2 aPos;  // Position d'entrée en NDC (Normalized Device Coordinates) [-1,1]
layout (location = 1) in vec2 aUV;   // Coordonnées UV pour mapping texture

out vec2 vUV;  // Variable de sortie vers fragment shader

void main(){
    vUV = aUV;  // Passe les coordonnées UV au fragment shader
    gl_Position = vec4(aPos, 0.0, 1.0);  // Position finale: aPos en XY, Z=0 (plan), W=1
}
)";

// SHADER FRAGMENT POUR FOND
static const char* BG_FS = R"(#version 330 core
in vec2 vUV;        // Coordonnées UV reçues du vertex shader
out vec4 FragColor; // Couleur finale du fragment

uniform sampler2D uTex;  // Texture uniforme (l'image de fond)

void main(){
    FragColor = texture(uTex, vUV);  // Échantillonne la texture aux coordonnées UV
}
)";

// SHADER VERTEX POUR LIGNES (CUBE/AXES)
static const char* LINE_VS = R"(#version 330 core
layout (location = 0) in vec3 aPos;  // Position 3D d'entrée

uniform mat4 uMVP;  // Matrice Model-View-Projection uniforme

void main(){
    gl_Position = uMVP * vec4(aPos, 1.0);  // Transformation complète: MVP * position
}
)";

// GEOMETRY SHADER POUR ÉPAISSIR LES LIGNES
static const char* LINE_GS = R"(#version 330 core
layout(lines) in;                           // Entrée: lignes (2 sommets)
layout(triangle_strip, max_vertices = 4) out; // Sortie: triangle_strip (4 sommets max)

uniform float uThicknessPx;   // Épaisseur souhaitée en pixels
uniform vec2  uViewport;      // Taille du framebuffer en pixels (largeur, hauteur)

void main(){
    // Récupération des positions en clip-space du vertex shader
    vec4 p0 = gl_in[0].gl_Position;  // Premier sommet de la ligne
    vec4 p1 = gl_in[1].gl_Position;  // Deuxième sommet de la ligne

    // Conversion vers NDC (Normalized Device Coordinates)
    vec2 ndc0 = p0.xy / p0.w;  // Division perspective pour premier point
    vec2 ndc1 = p1.xy / p1.w;  // Division perspective pour deuxième point

    // Calcul de la direction et normale de la ligne
    vec2 dir = ndc1 - ndc0;    // Direction de la ligne
    float len = length(dir);   // Longueur de la direction
    vec2 n = (len > 1e-6) ? normalize(vec2(-dir.y, dir.x)) : vec2(0.0, 1.0);  // Normale perpendiculaire

    // Conversion pixels vers NDC
    vec2 px2ndc = 2.0 / uViewport;  // Facteur de conversion: 1 pixel = 2/viewport
    vec2 off = n * uThicknessPx * px2ndc;  // Offset en NDC pour l'épaisseur

    // Conservation de la profondeur (coordonnée Z)
    float z0 = p0.z / p0.w;  // Profondeur normalisée premier point
    float z1 = p1.z / p1.w;  // Profondeur normalisée deuxième point

    // Création du quad épais en NDC (4 sommets)
    vec4 v0 = vec4(ndc0 - off, z0, 1.0);  // Coin bas-gauche
    vec4 v1 = vec4(ndc0 + off, z0, 1.0);  // Coin bas-droit
    vec4 v2 = vec4(ndc1 - off, z1, 1.0);  // Coin haut-gauche
    vec4 v3 = vec4(ndc1 + off, z1, 1.0);  // Coin haut-droit

    // Émission des 4 sommets pour former le quad
    gl_Position = v0; EmitVertex();
    gl_Position = v1; EmitVertex();
    gl_Position = v2; EmitVertex();
    gl_Position = v3; EmitVertex();
    EndPrimitive();
}
)";

// SHADER FRAGMENT POUR LIGNES
static const char* LINE_FS = R"(#version 330 core
out vec4 FragColor;     // Couleur finale du fragment
uniform vec3 uColor;    // Couleur uniforme (RGB)

void main(){
    FragColor = vec4(uColor, 1.0);  // Couleur avec alpha=1.0 (opaque)
}
)";

// === FONCTIONS UTILITAIRES SHADERS ===
// -------------------- GL : utils shaders -------------------------------
// Compilation d'un shader avec gestion d'erreurs
static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);  // Création du shader (GL_VERTEX_SHADER, GL_FRAGMENT_SHADER, etc.)
    glShaderSource(s, 1, &src, nullptr);  // Attachement du code source
    glCompileShader(s);  // Compilation

    GLint ok = GL_FALSE;  // Variable pour vérifier le statut
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);  // Récupération du statut de compilation
    if (!ok) {  // Si compilation échouée
        GLint logLen = 0;  // Longueur du message d'erreur
        glGetShaderiv(s, GL_INFO_LOG_LENGTH, &logLen);  // Récupération de la longueur

        std::vector<GLchar> log(std::max(1, logLen));  // Buffer pour le message d'erreur
        glGetShaderInfoLog(s, logLen, nullptr, log.data());  // Récupération du message

        std::cerr << "Shader compile error ("
                  << (type == GL_VERTEX_SHADER ? "vertex" : (type == GL_GEOMETRY_SHADER ? "geometry" : "fragment"))
                  << "):\n" << log.data() << std::endl;  // Affichage de l'erreur

        glDeleteShader(s);  // Nettoyage du shader
        throw std::runtime_error("Shader compile failed");  // Exception
    }
    return s;  // Retour du shader compilé
}

// Liaison des shaders en programme
static GLuint linkProgram(const std::vector<GLuint>& shaders) {
    GLuint p = glCreateProgram();  // Création du programme
    for (auto s : shaders) glAttachShader(p, s);  // Attachement de tous les shaders
    glLinkProgram(p);  // Liaison

    GLint ok = GL_FALSE;  // Variable pour vérifier le statut
    glGetProgramiv(p, GL_LINK_STATUS, &ok);  // Récupération du statut de liaison
    if (!ok) {  // Si liaison échouée
        GLint logLen = 0;  // Longueur du message d'erreur
        glGetProgramiv(p, GL_INFO_LOG_LENGTH, &logLen);  // Récupération de la longueur

        std::vector<GLchar> log(std::max(1, logLen));  // Buffer pour le message d'erreur
        glGetProgramInfoLog(p, logLen, nullptr, log.data());  // Récupération du message

        std::cerr << "Program link error:\n" << log.data() << std::endl;  // Affichage de l'erreur

        glDeleteProgram(p);  // Nettoyage du programme
        throw std::runtime_error("Program link failed");  // Exception
    }
    return p;  // Retour du programme lié
}

// === FONCTIONS MATRICES AR ===
// -------------------- AR : Matrices ---------------------------
// Conversion matrice intrinsèque OpenCV vers matrice projection OpenGL
glm::mat4 projectionFromCV(const cv::Mat& K, float w, float h, float n, float f) {
    // K = [ fx  0  cx;  0  fy  cy;  0   0   1 ] - Matrice intrinsèque OpenCV
    double fx = K.at<double>(0,0);  // Focale X (pixels)
    double fy = K.at<double>(1,1);  // Focale Y (pixels)
    double cx = K.at<double>(0,2);  // Centre X (pixels)
    double cy = K.at<double>(1,2);  // Centre Y (pixels)

    glm::mat4 P(0.0f);  // Matrice projection initialisée à zéro
    P[0][0] =  2.0f * static_cast<float>(fx) / w;  // Facteur d'échelle X
    P[1][1] =  2.0f * static_cast<float>(fy) / h;  // Facteur d'échelle Y
    P[2][0] =  1.0f - 2.0f * static_cast<float>(cx) / w;  // Translation X
    P[2][1] =  2.0f * static_cast<float>(cy) / h - 1.0f;  // Translation Y
    P[2][2] = -(f + n) / (f - n);  // Facteur de profondeur
    P[2][3] = -1.0f;  // Perspective
    P[3][2] = -2.0f * f * n / (f - n);  // Translation de profondeur
    return P;  // Retour de la matrice projection
}

// Calcul de la matrice Model-View à partir des paramètres de pose OpenCV
glm::mat4 getModelViewMatrix() {
    // OpenCV: X_cam = R * X_obj + t (transformation objet vers caméra)
    // OpenGL view: X_cam_gl = cvToGl * (R * X + t) (conversion système de coordonnées)
    cv::Mat R;  // Matrice de rotation 3x3
    cv::Rodrigues(rvec, R);  // Conversion vecteur Rodrigues vers matrice rotation
    cv::Mat viewMatrix = cv::Mat::eye(4, 4, CV_64F);  // Matrice 4x4 identité
    R.copyTo(viewMatrix(cv::Rect(0, 0, 3, 3)));  // Copie rotation dans coin supérieur gauche
    tvec.copyTo(viewMatrix(cv::Rect(3, 0, 1, 3)));  // Copie translation dans dernière colonne

    // Conversion système de coordonnées OpenCV vers OpenGL
    // OpenCV (x→, y↓, z→) -> OpenGL (x→, y↑, z←)
    cv::Mat cvToGl = (cv::Mat_<double>(4, 4) <<
         1,  0,  0, 0,  // X reste identique
         0, -1,  0, 0,  // Y inversé (flip vertical)
         0,  0, -1, 0,  // Z inversé (flip depth)
         0,  0,  0, 1); // W reste identique
    viewMatrix = cvToGl * viewMatrix;  // Application de la transformation

    // Conversion en float et transposition pour GLM (column-major)
    cv::Mat view32f; viewMatrix.convertTo(view32f, CV_32F);  // Conversion double vers float
    cv::Mat view32fT = view32f.t();  // Transposition (row-major vers column-major)
    return glm::make_mat4(view32fT.ptr<float>());  // Création matrice GLM
}

// === FONCTIONS OPENCV ===
// -------------------- OpenCV : calibration/pose ---------------
// Chargement des paramètres de calibration caméra
void loadCalibration(const std::string& filename) {
    cv::FileStorage fs(filename, cv::FileStorage::READ);  // Ouverture fichier YAML
    if (!fs.isOpened()) throw std::runtime_error("Impossible d'ouvrir " + filename);  // Vérification ouverture
    fs["camera_matrix"] >> cameraMatrix;  // Lecture matrice intrinsèque
    fs["distortion_coefficients"] >> distCoeffs;  // Lecture coefficients distortion
}

// Estimation de la pose de l'objet (PnP - Perspective-n-Point)
void estimatePose() {
    // Définition des points 3D de l'objet (feuille A4 en millimètres)
    std::vector<cv::Point3f> objectPoints = {
        {0, 0, 0}, {210, 0, 0}, {210, 297, 0}, {0, 297, 0}  // Coin bas-gauche, bas-droit, haut-droit, haut-gauche
    };

    // Points correspondants en coordonnées image (pixels)
    std::vector<cv::Point2f> imagePoints = {
        {283, 88}, {156, 168}, {348, 320}, {472, 193}  // Coordonnées des coins dans l'image
    };
    
    cv::solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec);  // Résolution PnP
}

// === STRUCTURES ET GÉOMÉTRIES ===
// -------------------- Géométries (VAO/VBO/EBO) ---------------
// Structure pour stocker les objets OpenGL
struct Mesh {
    GLuint vao = 0;    // Vertex Array Object (conteneur des attributs)
    GLuint vbo = 0;    // Vertex Buffer Object (données des sommets)
    GLuint ebo = 0;    // Element Buffer Object (indices des sommets)
    GLsizei count = 0; // Nombre d'indices ou de sommets
};

// Création d'un quad plein-écran pour le fond texturé
Mesh createBackgroundQuad() {
    // Données: 2 triangles (6 sommets), position NDC + coordonnées UV
    float data[] = {
        //   x     y      u    v
        -1.f, -1.f,     0.f, 0.f,  // Coin bas-gauche
         1.f, -1.f,     1.f, 0.f,  // Coin bas-droit
         1.f,  1.f,     1.f, 1.f,  // Coin haut-droit

        -1.f, -1.f,     0.f, 0.f,  // Coin bas-gauche (triangle 2)
         1.f,  1.f,     1.f, 1.f,  // Coin haut-droit (triangle 2)
        -1.f,  1.f,     0.f, 1.f   // Coin haut-gauche
    };
    Mesh m; m.count = 6;  // 6 sommets pour 2 triangles
    glGenVertexArrays(1, &m.vao);  // Génération VAO
    glGenBuffers(1, &m.vbo);       // Génération VBO
    glBindVertexArray(m.vao);       // Liaison VAO
    glBindBuffer(GL_ARRAY_BUFFER, m.vbo);  // Liaison VBO
    glBufferData(GL_ARRAY_BUFFER, sizeof(data), data, GL_STATIC_DRAW);  // Upload données
    glEnableVertexAttribArray(0);  // Activation attribut position
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)0);  // Configuration position
    glEnableVertexAttribArray(1);  // Activation attribut UV
    glVertexAttribPointer(1,  2, GL_FLOAT, GL_FALSE, 4*sizeof(float), (void*)(2*sizeof(float)));  // Configuration UV
    glBindVertexArray(0);  // Déliaison VAO
    return m;  // Retour du mesh
}

// Création d'un cube en fil de fer
Mesh createCubeWireframe(float size) {
    const float s = size;  // Taille du cube
    // 8 sommets du cube (2 faces: z- et z+)
    const float V[] = {
        -s,-s,-s,  +s,-s,-s,  +s,+s,-s,  -s,+s,-s, // 0..3 face z- (arrière)
        -s,-s,+s,  +s,-s,+s,  +s,+s,+s,  -s,+s,+s  // 4..7 face z+ (avant)
    };

    // 12 arêtes du cube (24 indices)
    const GLuint E[] = {
        0,1, 1,2, 2,3, 3,0,    // Face arrière (z-)
        4,5, 5,6, 6,7, 7,4,    // Face avant (z+)
        0,4, 1,5, 2,6, 3,7     // Arêtes verticales
    };

    Mesh m; m.count = static_cast<GLsizei>(sizeof(E)/sizeof(E[0]));  // Nombre d'indices
    glGenVertexArrays(1, &m.vao);  // Génération VAO
    glGenBuffers(1, &m.vbo);       // Génération VBO
    glGenBuffers(1, &m.ebo);       // Génération EBO

    glBindVertexArray(m.vao);  // Liaison VAO
    glBindBuffer(GL_ARRAY_BUFFER, m.vbo);  // Liaison VBO
    glBufferData(GL_ARRAY_BUFFER, sizeof(V), V, GL_STATIC_DRAW);  // Upload sommets

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m.ebo);  // Liaison EBO
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(E), E, GL_STATIC_DRAW);  // Upload indices

    glEnableVertexAttribArray(0);  // Activation attribut position
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3*sizeof(float), (void*)0);  // Configuration position

    glBindVertexArray(0);  // Déliaison VAO
    return m;  // Retour du mesh
}

// Structure pour les axes de coordonnées
struct Axes {
    Mesh x, y, z;  // Un mesh par axe (X, Y, Z)
};

// Création des axes de coordonnées
Axes createAxes(float L) {
    Axes A{};  // Structure axes

    // Lambda pour créer une ligne entre deux points
    auto makeLine = [](float x1, float y1, float z1,
                       float x2, float y2, float z2) {
        Mesh m;
        m.count = 2;  // 2 sommets pour une ligne

        const float V[6] = { x1, y1, z1,  x2, y2, z2 };  // Données de la ligne

        glGenVertexArrays(1, &m.vao);  // Génération VAO
        glGenBuffers(1, &m.vbo);       // Génération VBO

        glBindVertexArray(m.vao);  // Liaison VAO
        glBindBuffer(GL_ARRAY_BUFFER, m.vbo);  // Liaison VBO
        glBufferData(GL_ARRAY_BUFFER, sizeof(V), V, GL_STATIC_DRAW);  // Upload données

        glEnableVertexAttribArray(0);  // Activation attribut position
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE,
                              3 * sizeof(float), (void*)0);  // Configuration position

        glBindVertexArray(0);  // Déliaison VAO
        return m;  // Retour du mesh
    };

    // Création des 3 axes
    A.x = makeLine(0.f, 0.f, 0.f,  L,  0.f, 0.f);  // Axe X (rouge)
    A.y = makeLine(0.f, 0.f, 0.f,  0.f,  L,  0.f);  // Axe Y (vert)
    A.z = makeLine(0.f, 0.f, 0.f,  0.f, 0.f,  L );  // Axe Z (bleu)
    return A;  // Retour des axes
}

// === FONCTIONS TEXTURE ===
// -------------------- Texture OpenCV -> OpenGL ----------------
// Conversion d'une image OpenCV en texture OpenGL
GLuint createTextureFromMat(const cv::Mat& imgRGBorRGBA) {
    if (imgRGBorRGBA.empty()) throw std::runtime_error("Image OpenCV vide.");  // Vérification image

    GLuint tex=0;  // ID de la texture
    glGenTextures(1, &tex);  // Génération texture
    glBindTexture(GL_TEXTURE_2D, tex);  // Liaison texture

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);  // Alignement des pixels

    // Détermination du format selon le nombre de canaux
    GLint internalFormat = GL_RGB8;   // Format interne par défaut
    GLenum format = GL_RGB;           // Format des données par défaut
    if (imgRGBorRGBA.channels() == 4) { internalFormat = GL_RGBA8; format = GL_RGBA; }      // 4 canaux
    else if (imgRGBorRGBA.channels() == 3) { internalFormat = GL_RGB8;  format = GL_RGB; }  // 3 canaux
    else if (imgRGBorRGBA.channels() == 1) { internalFormat = GL_R8;    format = GL_RED; }   // 1 canal

    // Création de la texture
    glTexImage2D(GL_TEXTURE_2D, 0, internalFormat,
                 imgRGBorRGBA.cols, imgRGBorRGBA.rows, 0,
                 format, GL_UNSIGNED_BYTE, imgRGBorRGBA.data);  // Upload données image

    // Configuration des paramètres de texture
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);  // Filtrage minification
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);  // Filtrage magnification
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);  // Wrapping S
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);  // Wrapping T

    glBindTexture(GL_TEXTURE_2D, 0);  // Déliaison texture
    return tex;  // Retour de l'ID texture
}

// === PROGRAMME PRINCIPAL ===
// -------------------- Programme principal ---------------------
int main() {
    try {  // Gestion des exceptions
        // === INITIALISATION AR ===
        // Calcul du calibrage + PnP
        loadCalibration("../../data/camera.yaml");  // Chargement calibration caméra
        estimatePose();  // Estimation pose objet

        // === CHARGEMENT IMAGE ===
        // L'image
        cv::Mat image = cv::imread("../../data/image_1.jpg", cv::IMREAD_UNCHANGED);  // Chargement image
        if (image.empty()) { std::cerr << "Image not found!\n"; return -1; }  // Vérification chargement
        if (image.channels() == 3) cv::cvtColor(image, image, cv::COLOR_BGR2RGB);  // Conversion BGR vers RGB
        else if (image.channels() == 4) cv::cvtColor(image, image, cv::COLOR_BGRA2RGBA);  // Conversion BGRA vers RGBA
        cv::flip(image, image, 0);  // Flip vertical (OpenCV Y vers le bas, OpenGL Y vers le haut)

        // === INITIALISATION OPENGL ===
        // Init GLFW/GL
        if (!glfwInit()) return -1;  // Initialisation GLFW
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);  // Version OpenGL majeure
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);  // Version OpenGL mineure
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);  // Profil core OpenGL
    #ifdef __APPLE__
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);  // Compatibilité forward sur Mac
    #endif
        const int W=640, H=480;  // Dimensions fenêtre
        GLFWwindow* window = glfwCreateWindow(W, H, "ARCube", nullptr, nullptr);  // Création fenêtre
        if (!window) { glfwTerminate(); return -1; }  // Vérification création
        glfwMakeContextCurrent(window);  // Activation contexte OpenGL
        glfwSwapInterval(1);  // Synchronisation verticale

        // Initialisation GLEW
        glewExperimental = GL_TRUE;  // Mode expérimental pour core profile
        if (glewInit() != GLEW_OK) {  // Initialisation GLEW
            std::cerr << "GLEW init failed\n";
            return -1;
        }
        glGetError();  // Purge erreur OpenGL potentielle de GLEW

        // === COMPILATION SHADERS ===
        // --- Shaders ---
        // Shaders pour le fond (VS+FS), affichage de l'image sur un plan texturé
        GLuint bgVS = compileShader(GL_VERTEX_SHADER,   BG_VS);  // Compilation vertex shader fond
        GLuint bgFS = compileShader(GL_FRAGMENT_SHADER, BG_FS);  // Compilation fragment shader fond
        GLuint bgProgram = linkProgram({ bgVS, bgFS });  // Liaison programme fond
        glDeleteShader(bgVS); glDeleteShader(bgFS);  // Nettoyage shaders individuels

        // Shaders pour le tracé des lignes (cube + axes)
        GLuint lineVS = compileShader(GL_VERTEX_SHADER,   LINE_VS);  // Compilation vertex shader lignes
        GLuint lineGS = compileShader(GL_GEOMETRY_SHADER, LINE_GS);  // Compilation geometry shader lignes
        GLuint lineFS = compileShader(GL_FRAGMENT_SHADER, LINE_FS);  // Compilation fragment shader lignes
        GLuint lineProgram = linkProgram({ lineVS, lineGS, lineFS });  // Liaison programme lignes
        glDeleteShader(lineVS); glDeleteShader(lineGS); glDeleteShader(lineFS);  // Nettoyage shaders

        // === CRÉATION GÉOMÉTRIES ===
        // Nos géométries : plan, cube, axes
        Mesh bg   = createBackgroundQuad();  // Quad plein-écran pour fond
        Mesh cube = createCubeWireframe(50.0f);  // Cube fil de fer taille 50
        Axes axes = createAxes(210.0f);  // Axes (X=R, Y=G, Z=B), longueur 210 mm

        // === CRÉATION TEXTURE ===
        // Texture du fond, l'image
        GLuint bgTex = createTextureFromMat(image);  // Conversion image OpenCV vers texture OpenGL

        // === CONFIGURATION OPENGL ===
        // États GL
        glEnable(GL_DEPTH_TEST);  // Activation test de profondeur
        glClearColor(0.05f, 0.05f, 0.06f, 1.0f);  // Couleur de fond (gris foncé)

        // === CALCUL MATRICES AR ===
        // Matrices AR
        glm::mat4 projection = projectionFromCV(cameraMatrix, float(W), float(H), 0.1f, 1000.0f);  // Matrice projection
        glm::mat4 view       = getModelViewMatrix();  // Matrice view
        glm::mat4 model      = glm::mat4(1.0f);  // Matrice model (identité)

        // === RÉCUPÉRATION UNIFORMES ===
        // Uniform locations
        GLint bg_uTex         = glGetUniformLocation(bgProgram,   "uTex");  // Location texture fond
        GLint line_uMVP       = glGetUniformLocation(lineProgram, "uMVP");  // Location matrice MVP
        GLint line_uColor     = glGetUniformLocation(lineProgram, "uColor");  // Location couleur lignes
        GLint line_uThickness = glGetUniformLocation(lineProgram, "uThicknessPx");  // Location épaisseur
        GLint line_uViewport  = glGetUniformLocation(lineProgram, "uViewport");  // Location viewport

        const float THICKNESS_PX = 3.0f;  // Épaisseur des lignes en pixels pour le geometry shader

        // === BOUCLE DE RENDU ===
        while (!glfwWindowShouldClose(window)) {  // Boucle principale
            glfwPollEvents();  // Traitement événements

            // === GESTION VIEWPORT ===
            int fbw, fbh;  // Taille framebuffer réelle (HiDPI inclus)
            glfwGetFramebufferSize(window, &fbw, &fbh);  // Récupération taille framebuffer
            glViewport(0, 0, fbw, fbh);  // Configuration viewport

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);  // Nettoyage buffers

            // === RENDU FOND ===
            // Fond texturé (depth OFF), notre image
            glDisable(GL_DEPTH_TEST);  // Désactivation test profondeur pour fond
            glUseProgram(bgProgram);  // Activation programme fond
            glActiveTexture(GL_TEXTURE0);  // Activation unité texture 0
            glBindTexture(GL_TEXTURE_2D, bgTex);  // Liaison texture fond
            glUniform1i(bg_uTex, 0);  // Passage texture au shader

            glBindVertexArray(bg.vao);  // Liaison VAO fond
            glDrawArrays(GL_TRIANGLES, 0, bg.count);  // Rendu triangles
            glBindVertexArray(0);  // Déliaison VAO
            glBindTexture(GL_TEXTURE_2D, 0);  // Déliaison texture

            // === RENDU OBJETS 3D ===
            // Cube + Axes (depth ON) — lignes épaisses via GS
            glEnable(GL_DEPTH_TEST);  // Activation test profondeur pour objets 3D
            glm::mat4 MVP = projection * view * model;  // Calcul matrice MVP

            glUseProgram(lineProgram);  // Activation programme lignes
            glUniformMatrix4fv(line_uMVP, 1, GL_FALSE, glm::value_ptr(MVP));  // Passage matrice MVP
            glUniform2f(line_uViewport, (float)fbw, (float)fbh);  // Passage taille viewport
            glUniform1f(line_uThickness, THICKNESS_PX);  // Passage épaisseur

            // === RENDU CUBE ===
            // Cube, contours en noir
            glUniform3f(line_uColor, 0.f, 0.f, 0.f);  // Couleur noire
            glBindVertexArray(cube.vao);  // Liaison VAO cube
            glDrawElements(GL_LINES, cube.count, GL_UNSIGNED_INT, 0);  // Rendu lignes avec indices
            glBindVertexArray(0);  // Déliaison VAO

            // === RENDU AXES ===
            // Axes en couleurs
            glBindVertexArray(axes.x.vao);  // Liaison VAO axe X
            glUniform3f(line_uColor, 1.f, 0.f, 0.f);  // Couleur rouge
            glDrawArrays(GL_LINES, 0, axes.x.count);  // Rendu axe X

            glBindVertexArray(axes.y.vao);  // Liaison VAO axe Y
            glUniform3f(line_uColor, 0.f, 1.f, 0.f);  // Couleur verte
            glDrawArrays(GL_LINES, 0, axes.y.count);  // Rendu axe Y

            glBindVertexArray(axes.z.vao);  // Liaison VAO axe Z
            glUniform3f(line_uColor, 0.f, 0.f, 1.f);  // Couleur bleue
            glDrawArrays(GL_LINES, 0, axes.z.count);  // Rendu axe Z

            glBindVertexArray(0);  // Déliaison VAO

            glfwSwapBuffers(window);  // Échange buffers (double buffering)
        }

        // === NETTOYAGE ===
        // C'est fini !
        glDeleteProgram(bgProgram);  // Suppression programme fond
        glDeleteProgram(lineProgram);  // Suppression programme lignes
        glDeleteTextures(1, &bgTex);  // Suppression texture fond

        // Suppression VAO/VBO fond
        glDeleteVertexArrays(1, &bg.vao);
        glDeleteBuffers(1, &bg.vbo);

        // Suppression VAO/VBO/EBO cube
        glDeleteVertexArrays(1, &cube.vao);
        glDeleteBuffers(1, &cube.vbo);
        glDeleteBuffers(1, &cube.ebo);

        // Suppression VAO/VBO axes
        glDeleteVertexArrays(1, &axes.x.vao);
        glDeleteBuffers(1, &axes.x.vbo);
        glDeleteVertexArrays(1, &axes.y.vao);
        glDeleteBuffers(1, &axes.y.vbo);
        glDeleteVertexArrays(1, &axes.z.vao);
        glDeleteBuffers(1, &axes.z.vbo);

        glfwDestroyWindow(window);  // Destruction fenêtre
        glfwTerminate();  // Terminaison GLFW
        return 0;  // Succès

    } catch (const std::exception& e) {  // Gestion exceptions
        std::cerr << "Fatal: " << e.what() << std::endl;  // Affichage erreur
        return -1;  // Échec
    }
}