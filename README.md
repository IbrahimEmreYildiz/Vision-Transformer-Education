# Vision Transformer (ViT) Uygulaması

Bu depo, Vision Transformer (ViT) mimarisinin temel prensiplerini ve eğitim sürecini içermektedir. ViT, görüntüleri pikseller yerine yama (patch) dizileri olarak işleyerek 'Self-Attention' mekanizmasını görsel verilere uygular.

## Mimari Genel Bakış

ViT mimarisi şu temel adımlardan oluşur:
1. **Patch Partitioning:** Giriş görüntüsü (örneğin 224x224) sabit boyutlu parçalara (örneğin 16x16) bölünür.
2. **Linear Projection:** Her parça düzleştirilir ve düşük boyutlu bir vektör alanına yansıtılır.
3. **Position Embeddings:** Parçaların görüntüdeki konum bilgilerini korumak için vektörlere konum bilgisi eklenir.
4. **Transformer Encoder:** Çok kafalı öz-dikkat (Multi-head Self-Attention) ve MLP bloklarından oluşan katmanlar veriyi işler.
5. **MLP Head:** Sınıflandırma işleminin yapıldığı son katman.

## Özellikler

- **Global Context:** CNN'lerin aksine, ilk katmandan itibaren tüm görüntü üzerinde ilişki kurabilir.
- **Scalability:** Büyük veri setlerinde (JFT-300M gibi) eğitildiğinde ResNet gibi modelleri geride bırakır.
- **End-to-End:** Tamamen Transformer tabanlıdır, konvolüsyon içermez.

## Kurulum

```bash
pip install torch torchvision timm