import org.apache.spark.{SparkConf, SparkContext}
import scala.collection.mutable
import java.io.PrintWriter

object task2 {

  
  private def isInt(s: String): Boolean = s.matches("""^-?\d+$""")

  
  private def parseArgs(args: Array[String]): (String, String, Int, Int) = {
    if (args.length < 4) {
      System.err.println("ERROR: Not enough arguments.")
      System.exit(1)
    }

    val ints = args.filter(isInt)
    val nonInts = args.filterNot(isInt)

    if (ints.length < 2 || nonInts.length < 2) {
      System.err.println("ERROR: Could not parse arguments: " + args.mkString(" "))
      System.exit(1)
    }

    val k = ints(ints.length - 2).toInt
    val support = ints(ints.length - 1).toInt

    val inputPath = nonInts(nonInts.length - 2)
    val outputPath = nonInts(nonInts.length - 1)

    (inputPath, outputPath, k, support)
  }

  
  private def splitCSV(line: String): Array[String] = line.split(",", -1)

  private def stripBOM(s: String): String =
    if (s != null && s.nonEmpty && s.charAt(0) == '\uFEFF') s.substring(1) else s

  private def normalizeProductId(raw: String): String = {
    val t = raw.trim
    val noDot0 = if (t.endsWith(".0")) t.dropRight(2) else t
    try { noDot0.toInt.toString } catch { case _: Throwable => noDot0 }
  }

  // ---------- Apriori (local, per partition) ----------
  // itemsets represented as Vector[String] sorted lexicographically
  private def aprioriLocal(baskets: Array[Set[String]], localSupport: Int): Set[Vector[String]] = {
    if (baskets.isEmpty) return Set.empty

    val result = mutable.Set[Vector[String]]()

    // L1
    val itemCount = mutable.Map[String, Int]().withDefaultValue(0)
    baskets.foreach(b => b.foreach(it => itemCount(it) += 1))
    var freqK: Set[Vector[String]] =
      itemCount.collect { case (it, c) if c >= localSupport => Vector(it) }.toSet

    if (freqK.isEmpty) return Set.empty
    result ++= freqK

    var k = 2
    while (freqK.nonEmpty) {
      val prev = freqK.toArray.sorted(Ordering.by[Vector[String], String](_.mkString("\u0001")))

      // candidate gen (join)
      val cand = mutable.Set[Vector[String]]()
      var i = 0
      while (i < prev.length) {
        var j = i + 1
        while (j < prev.length) {
          val a = prev(i)
          val b = prev(j)
          if (a.dropRight(1) == b.dropRight(1)) {
            val merged = (a ++ b).distinct.sorted
            if (merged.length == k) cand += merged.toVector
            j += 1
          } else {
            j = prev.length
          }
        }
        i += 1
      }

      if (cand.isEmpty) return result.toSet

      // count candidates
      val candCount = mutable.Map[Vector[String], Int]().withDefaultValue(0)
      val candArr = cand.toArray
      baskets.foreach { basket =>
        candArr.foreach { c =>
          if (c.forall(basket.contains)) candCount(c) += 1
        }
      }

      val nextFreq = candCount.collect { case (c, ct) if ct >= localSupport => c }.toSet
      if (nextFreq.isEmpty) return result.toSet

      result ++= nextFreq
      freqK = nextFreq
      k += 1
    }

    result.toSet
  }

  // Output Format
  private def formatItemsets(itemsets: Seq[Vector[String]]): String = {
    val sorted = itemsets.sortBy(x => (x.length, x.mkString("\u0001")))

    val blocks = sorted.groupBy(_.length).toSeq.sortBy(_._1).map { case (_, group) =>
      val line = group.map { it =>
        if (it.length == 1) s"('${it.head}')"
        else "(" + it.map(x => s"'$x'").mkString(", ") + ")"
      }.mkString(",")
      line
    }

    blocks.mkString("\n\n")
  }

  def main(args: Array[String]): Unit = {
    val (inputPath, outputPath, filterK, support) = parseArgs(args)

    val conf = new SparkConf().setAppName("task2")
    val sc = new SparkContext(conf)

    val t0 = System.nanoTime()

    // ---- Read raw CSV
    val raw = sc.textFile(inputPath)
    val header = stripBOM(raw.first())
    val data = raw.filter(line => stripBOM(line) != header)

    // ---- Column indices (per prompt: PRODUCT_ID is Column F => index 5)
    val IDX_DATE = 0
    val IDX_CUSTOMER = 1
    val IDX_PRODUCT = 5

    // ---- (DATE-CUSTOMER_ID, PRODUCT_ID)
    val pairs = data.map { line =>
      val row = splitCSV(stripBOM(line))
      val dt = row(IDX_DATE).trim
      val cust = row(IDX_CUSTOMER).trim
      val prod = normalizeProductId(row(IDX_PRODUCT))
      (s"$dt-$cust", prod)
    }

    // ---- Build baskets: DATE-CUSTOMER_ID -> distinct products
    val basketsKV = pairs.groupByKey().mapValues(it => it.toSet)

    // ---- Filter baskets size > k, keep only item sets
    val baskets = basketsKV
      .filter { case (_, items) => items.size > filterK }
      .map { case (_, items) => items }

    val totalBaskets = baskets.count()
    if (totalBaskets == 0) {
      val pw = new PrintWriter(outputPath)
      pw.write("Candidates:\n\nFrequent Itemsets:\n")
      pw.close()
      val t1 = System.nanoTime()
      println(f"Duration: ${(t1 - t0) / 1e9}%.2f seconds")
      sc.stop()
      return
    }

    // ---- SON Pass 1: local candidates per partition
    val candidates = baskets.mapPartitions { iter =>
      val part = iter.toArray
      val partSize = part.length
      if (partSize == 0) Iterator.empty
      else {
        val localSupport = math.max(1, math.ceil(support.toDouble * partSize / totalBaskets).toInt)
        aprioriLocal(part, localSupport).iterator
      }
    }.distinct().collect().toSeq

    // Group candidates by size for faster counting in pass2
    val candBySize: Map[Int, Array[Vector[String]]] =
      candidates.groupBy(_.length).view.mapValues(_.toArray).toMap

    val bcCandBySize = sc.broadcast(candBySize)

    // ---- SON Pass 2: global counting
    val freq = baskets.flatMap { basket =>
      val bset = basket
      val out = mutable.ArrayBuffer[(Vector[String], Int)]()
      val m = bcCandBySize.value
      val maxK = bset.size
      var size = 1
      while (size <= maxK) {
        m.get(size).foreach { arr =>
          arr.foreach { c =>
            if (c.forall(bset.contains)) out += ((c, 1))
          }
        }
        size += 1
      }
      out
    }.reduceByKey(_ + _)
      .filter { case (_, ct) => ct >= support }
      .map(_._1)
      .collect()
      .toSeq

    // ---- Write output
    val candStr = formatItemsets(candidates)
    val freqStr = formatItemsets(freq)

    val pw = new PrintWriter(outputPath)
    pw.write("Candidates:\n")
    pw.write(candStr)
    pw.write("\n\nFrequent Itemsets:\n")
    pw.write(freqStr)
    pw.close()

    val t1 = System.nanoTime()
    println(f"Duration: ${(t1 - t0) / 1e9}%.2f seconds")

    sc.stop()
  }
}