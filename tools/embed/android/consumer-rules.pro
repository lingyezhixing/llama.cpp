# JNI entry points and callback methods are resolved by name from native code.
-keep class com.ggml.llama.embed.NativeBridge { *; }
-keep interface com.ggml.llama.embed.ProgressListener { *; }
-keep interface com.ggml.llama.embed.RequestListener { *; }
-keep interface com.ggml.llama.embed.NativeModelStateCallback { *; }
-keep interface com.ggml.llama.embed.LoadDoneListener { *; }
