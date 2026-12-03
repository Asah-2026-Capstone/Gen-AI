**Bot Asisten Bunga Syam Florist: Layanan AI**

---

Layanan AI untuk website Syam Florist. Layanan ini mengenali kebutuhan pelanggan dari kalimat yang mereka ketik, lalu backend aplikasi menampilkan produk yang sesuai dari katalog. Layanan ini juga membaca foto buket referensi yang diunggah pelanggan.



### **Permasalahan yang Diselesaikan**

#### **Latar belakang**

Syam Florist adalah UMKM toko bunga di Depok yang menjual buket bunga, buket uang, karangan bunga papan, standing flower, dan dekorasi acara. Setiap produk biasanya dibeli untuk acara tertentu, seperti wisuda, sidang, ulang tahun, pernikahan, peresmian usaha, atau ucapan duka cita. Karena itu, produk yang cocok sangat bergantung pada kebutuhan pelanggan.



#### **Masalah**

Pelanggan sulit menemukan produk yang sesuai dengan acara dan anggarannya tanpa bertanya langsung ke admin. Pelanggan sering menjelaskan kebutuhannya dengan bahasa sehari-hari, misalnya "temen aku baru lulus kuliah, budget 150rb". Kalimat seperti ini harus dipahami dulu sebelum admin bisa menyarankan produk.



Masalah ini menjadi lebih berat pada waktu tertentu:



* Saat musim sidang dan wisuda, jumlah pertanyaan meningkat tajam.
* Saat pemilik sedang mengerjakan dekorasi di luar toko, pertanyaan pelanggan tidak bisa langsung dibalas. 



Akibatnya, pelanggan menunggu lama, dan sebagian berpotensi membatalkan pembelian.



#### **Pengguna sasaran**

Pengguna sasaran model ini adalah pelanggan Syam Florist yang mencari dan memesan produk melalui website, tanpa perlu login. Mereka umumnya:



Mahasiswa yang mencari buket untuk teman yang wisuda atau sidang, sering dengan anggaran terbatas.

Pelanggan umum yang membeli bunga untuk ulang tahun, hari kasih sayang, atau sebagai penyemangat.

Perwakilan kantor atau instansi yang memesan karangan bunga untuk peresmian, pernikahan rekan kerja, atau ucapan duka cita.

Secara tidak langsung, admin dan pemilik toko juga terbantu, karena pertanyaan berulang tentang produk dan harga berkurang.



#### **Cara penanganan sebelum ada solusi**

Sebelum ada solusi ini, seluruh proses berjalan manual melalui WhatsApp dan Instagram:



* Pelanggan mengirim pesan berisi kebutuhan, acara, dan anggarannya.
* Admin membaca pesan satu per satu, lalu menebak produk yang cocok.
* Admin mengirim foto dan harga produk secara manual.
* Pelanggan menunggu balasan, lalu sering bertanya ulang tentang pilihan lain.



Cara ini lambat, bergantung pada ketersediaan admin, dan tidak bisa melayani banyak pelanggan sekaligus.



#### **Solusi yang dibangun**

Tim membangun model klasifikasi teks yang mengenali kebutuhan pelanggan dari kalimat yang mereka ketik di bot asisten bunga. Contohnya, kalimat "saya baru lulus kuliah" dikenali sebagai kebutuhan Wisuda.



Model mengelompokkan kebutuhan pelanggan ke dalam delapan label:

|Label|	Contoh kebutuhan|
|-|-|
|Wisuda|Kelulusan, perayaan gelar sarjana|
|Sidang|Sidang skripsi, sidang tesis, ujian pendadaran|
|Ulang Tahun|Ulang tahun, milad, sweet seventeen|
|Romantis|Hari kasih sayang, dinner romantis|
|Pernikahan|Resepsi, pemberkatan, ucapan happy wedding|
|Peresmian|Peresmian kantor, soft launching usaha|
|Dukacita|Ucapan belasungkawa, takziah, pemakaman|
|Penyemangat|Teman yang sedang sakit, sedih, atau galau|



Label yang sama dipakai sebagai tag acara pada produk di katalog. Setelah model menebak label, backend aplikasi mengambil maksimal tiga produk yang tag acaranya sesuai, stoknya tersedia, dan harganya sesuai anggaran pelanggan.



Dengan solusi ini, pelanggan bisa langsung melihat pilihan produk tanpa menunggu balasan admin, dan admin menerima lebih sedikit pertanyaan berulang.

