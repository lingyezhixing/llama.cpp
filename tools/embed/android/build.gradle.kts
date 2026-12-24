import java.io.File
import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.library") version "8.13.2"
    id("org.jetbrains.kotlin.android") version "2.3.0"
}

val hexagonPrebuiltTag = "b13689"
val hexagonPrebuiltSha256 = "0900ac99a2a83db62889a780bedd19699765c9fefa607169b3419d09de17c969"
val hexagonHostLib = "libggml-hexagon.so"
val hexagonSkelFiles = listOf(
    "libggml-htp-v73.so",
    "libggml-htp-v75.so",
    "libggml-htp-v79.so",
    "libggml-htp-v81.so",
    "libggml-htp-v85.so",
)
val hexagonPrebuiltFiles = listOf(hexagonHostLib) + hexagonSkelFiles
val prebuiltRoot = layout.buildDirectory.dir("prebuilt").get().asFile
val hexagonJniDir = File(prebuiltRoot, "jniLibs/arm64-v8a")
val hexagonAssetsDir = File(prebuiltRoot, "assets/hexagon")

fun sha256Hex(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buffer = ByteArray(1024 * 1024)
        while (true) {
            val n = input.read(buffer)
            if (n <= 0) break
            digest.update(buffer, 0, n)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}

val prepareHexagonPrebuilt = tasks.register("prepareHexagonPrebuilt") {
    description = "Download the pinned upstream Snapdragon release and extract the Hexagon NPU libraries"
    inputs.property("tag", hexagonPrebuiltTag)
    inputs.property("sha256", hexagonPrebuiltSha256)
    outputs.dir(hexagonJniDir)
    outputs.dir(hexagonAssetsDir)

    doLast {
        // skeletons are packaged as assets, not as JNI libraries
        for (name in hexagonSkelFiles) {
            File(hexagonJniDir, name).delete()
        }
        val outputsReady = File(hexagonJniDir, hexagonHostLib).isFile &&
            hexagonSkelFiles.all { File(hexagonAssetsDir, it).isFile }
        if (outputsReady) {
            return@doLast
        }

        prebuiltRoot.mkdirs()
        hexagonJniDir.mkdirs()
        hexagonAssetsDir.mkdirs()

        val archive = File(
            prebuiltRoot,
            "llama-$hexagonPrebuiltTag-bin-android-arm64-snapdragon.tar.gz"
        )
        val url = "https://github.com/ggml-org/llama.cpp/releases/download/" +
            "$hexagonPrebuiltTag/llama-$hexagonPrebuiltTag-bin-android-arm64-snapdragon.tar.gz"

        if (!archive.isFile || sha256Hex(archive) != hexagonPrebuiltSha256) {
            logger.lifecycle("Downloading $url")
            URI(url).toURL().openStream().use { input ->
                archive.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }

        val actualSha = sha256Hex(archive)
        if (actualSha != hexagonPrebuiltSha256) {
            archive.delete()
            throw GradleException(
                "Hexagon prebuilt archive checksum mismatch: expected $hexagonPrebuiltSha256, got $actualSha"
            )
        }

        val extractDir = File(prebuiltRoot, "extract")
        extractDir.deleteRecursively()
        extractDir.mkdirs()

        val entries = hexagonPrebuiltFiles.map { "llama-$hexagonPrebuiltTag/lib/$it" }
        val process = ProcessBuilder(
            listOf("tar", "-xzf", archive.absolutePath, "-C", extractDir.absolutePath) + entries
        ).redirectErrorStream(true).start()
        val output = process.inputStream.bufferedReader().readText()
        if (process.waitFor() != 0) {
            throw GradleException("failed to extract Hexagon prebuilt archive: $output")
        }

        for (name in hexagonPrebuiltFiles) {
            val src = File(extractDir, "llama-$hexagonPrebuiltTag/lib/$name")
            if (!src.isFile) {
                throw GradleException("missing file in Hexagon prebuilt archive: $name")
            }
            val dst = if (name == hexagonHostLib) File(hexagonJniDir, name) else File(hexagonAssetsDir, name)
            src.copyTo(dst, overwrite = true)
        }
    }
}

tasks.configureEach {
    val n = name
    if (n.startsWith("configureCMake") || n.startsWith("buildCMake") ||
        n.startsWith("externalNativeBuild") || n == "preBuild" ||
        n.contains("JniLibFolders")) {
        dependsOn(prepareHexagonPrebuilt)
    }
}

android {
    namespace = "com.ggml.llama.embed"
    compileSdk = 35
    ndkVersion = "29.0.13113456"

    defaultConfig {
        // Vulkan 1.1 entry points used by ggml-vulkan are available from API 28.
        minSdk = 28
        consumerProguardFiles("consumer-rules.pro")

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }

        externalNativeBuild {
            cmake {
                arguments += "-DLLAMA_EMBED_HEXAGON_DIR=${hexagonJniDir.absolutePath.replace('\\', '/')}"
            }
        }
    }

    sourceSets {
        getByName("main") {
            jniLibs.srcDir(File(prebuiltRoot, "jniLibs"))
            assets.srcDir(File(prebuiltRoot, "assets"))
        }
    }

    externalNativeBuild {
        cmake {
            path("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }

    buildFeatures {
        buildConfig = false
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
            excludes += listOf(
                "**/libllama-*-impl.so",
                "**/libllama-server-impl.so",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlin {
        compilerOptions {
            jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        }
    }
}

dependencies {
    api("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
}
