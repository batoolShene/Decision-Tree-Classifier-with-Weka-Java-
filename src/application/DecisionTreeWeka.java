package application;

import weka.classifiers.trees.J48;
import weka.classifiers.Evaluation;
import weka.core.Drawable;
import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.instance.Randomize;
import weka.gui.treevisualizer.PlaceNode2;
import weka.gui.treevisualizer.TreeVisualizer;

import javax.imageio.ImageIO;
import javax.swing.JFrame;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;

public class DecisionTreeWeka {
    public static void main(String[] args) {
        try {
            CSVLoader loader = new CSVLoader();
            loader.setSource(new File("C:\\Users\\batoo\\Downloads\\processed_dataset2222222222.csv"));
            Instances dataset = loader.getDataSet();

            dataset.setClassIndex(dataset.numAttributes() - 1);

            Randomize randomize = new Randomize();
            randomize.setInputFormat(dataset);
            Instances shuffledData = Filter.useFilter(dataset, randomize);

            System.out.println("Class Distribution (Full Dataset):");
            printClassDistribution(shuffledData);

            System.out.println("\nSplitting dataset into 70% training and 30% testing...");
            Instances[] split70_30 = splitDataset(shuffledData, 70);
            Instances training70 = split70_30[0];
            Instances test30 = split70_30[1];

            System.out.println("\nModel M1 (70/30 Split):");
            J48 treeM1 = new J48();
            treeM1.setUnpruned(false);
            treeM1.setConfidenceFactor(0.25f);
            treeM1.setMinNumObj(10);
            treeM1.buildClassifier(training70); 

            System.out.println("Decision Tree Structure:");
            System.out.println(treeM1.toString());

            if (treeM1 instanceof Drawable) {
                System.out.println("Tree is drawable.");
            } else {
                System.out.println("Tree is not drawable.");
            }

            String graphM1 = ((Drawable) treeM1).graph();
            System.out.println("Graph String:");
            System.out.println(graphM1);

            try (FileWriter writer = new FileWriter("C:\\Users\\batoo\\Downloads\\tree_graph_m1.txt")) {
                writer.write(graphM1);
                System.out.println("Graph string saved to: C:\\Users\\batoo\\Downloads\\tree_graph_m1.txt");
            } catch (IOException e) {
                e.printStackTrace();
            }

            Evaluation evalM1 = new Evaluation(training70);
            evalM1.evaluateModel(treeM1, test30);

            System.out.println("\nEvaluation Results for Model M1 (70/30 Split):");
            System.out.printf("Accuracy: %.2f%%\n", evalM1.pctCorrect());
            double weightedF1M1 = calculateWeightedFMeasure(evalM1, test30);
            System.out.printf("Weighted F1-Score: %.2f\n", weightedF1M1);

            System.out.println("\nConfusion Matrix for Model M1:");
            System.out.println(evalM1.toMatrixString());

            plotAndSaveDecisionTree(treeM1, "C:C:\\Users\\batoo\\Downloads\\tree_model_m1.png", "M1");

            System.out.println("\nSplitting dataset into 50% training and 50% testing...");
            Instances[] split50_50 = splitDataset(shuffledData, 50);
            Instances training50 = split50_50[0];
            Instances test50 = split50_50[1];

            System.out.println("\nModel M2 (50/50 Split):");
            J48 treeM2 = new J48();
            treeM2.setUnpruned(false);
            treeM2.setConfidenceFactor(0.25f); 
            treeM2.setMinNumObj(10); 
            treeM2.buildClassifier(training50);

            System.out.println("Decision Tree Structure:");
            System.out.println(treeM2.toString());

            if (treeM2 instanceof Drawable) {
                System.out.println("Tree is drawable.");
            } else {
                System.out.println("Tree is not drawable.");
            }

            String graphM2 = ((Drawable) treeM2).graph();
            System.out.println("Graph String:");
            System.out.println(graphM2);

            try (FileWriter writer = new FileWriter("C:\\Users\\batoo\\Downloads\\tree_graph_m2.txt")) {
                writer.write(graphM2);
                System.out.println("Graph string saved to: C:\\Users\\batoo\\Downloads\\tree_graph_m2.txt");
            } catch (IOException e) {
                e.printStackTrace();
            }

            Evaluation evalM2 = new Evaluation(training50);
            evalM2.evaluateModel(treeM2, test50);

            System.out.println("\nEvaluation Results for Model M2 (50/50 Split):");
            System.out.printf("Accuracy: %.2f%%\n", evalM2.pctCorrect());
            double weightedF1M2 = calculateWeightedFMeasure(evalM2, test50);
            System.out.printf("Weighted F1-Score: %.2f\n", weightedF1M2);

            System.out.println("\nConfusion Matrix for Model M2:");
            System.out.println(evalM2.toMatrixString());

            plotAndSaveDecisionTree(treeM2, "C:\\Users\\LENOVO\\Desktop\\tree_model_m2.png", "M2");
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private static void printClassDistribution(Instances dataset) {
        int numClasses = dataset.numClasses();
        int[] classCounts = new int[numClasses];
        for (int i = 0; i < dataset.numInstances(); i++) {
            int classIndex = (int) dataset.instance(i).classValue();
            classCounts[classIndex]++;
        }
        for (int i = 0; i < numClasses; i++) {
            double percentage = (double) classCounts[i] / dataset.numInstances() * 100;
            System.out.printf("Class %s: %.2f%%\n", dataset.classAttribute().value(i), percentage);
        }
    }

    private static Instances[] splitDataset(Instances dataset, int trainPercent) {
        int trainSize = (int) Math.round(dataset.numInstances() * trainPercent / 100.0);
        int testSize = dataset.numInstances() - trainSize;
        Instances trainingData = new Instances(dataset, 0, trainSize);
        Instances testData = new Instances(dataset, trainSize, testSize);
        return new Instances[]{trainingData, testData};
    }

    private static double calculateWeightedFMeasure(Evaluation eval, Instances dataset) throws Exception {
        int numClasses = dataset.numClasses();
        double weightedF1 = 0.0;
        double totalInstances = dataset.numInstances();

        for (int i = 0; i < numClasses; i++) {
            double precision = eval.precision(i);
            double recall = eval.recall(i);
            double f1 = (2 * precision * recall) / (precision + recall + 1e-6); 
            double classWeight = eval.numTruePositives(i) + eval.numFalseNegatives(i); 
            weightedF1 += f1 * (classWeight / totalInstances);
        }

        return weightedF1;
    }

    private static void plotAndSaveDecisionTree(J48 tree, String outputFilePath, String modelName) throws Exception {
        try {
            if (tree instanceof Drawable) {
                String graph = ((Drawable) tree).graph();

                TreeVisualizer tv = new TreeVisualizer(null, graph, new PlaceNode2());

                JFrame frame = new JFrame("Decision Tree - " + modelName);
                frame.setSize(3500, 2500); 
                frame.add(tv);
                frame.setVisible(true);

                tv.fitToScreen();
                tv.setScale(0.5, 0.5); 

                BufferedImage image = new BufferedImage(frame.getWidth(), frame.getHeight(), BufferedImage.TYPE_INT_RGB);
                Graphics2D g2d = image.createGraphics();
                frame.paint(g2d);
                g2d.dispose();

                File outputFile = new File(outputFilePath);
                File parentDir = outputFile.getParentFile();

                if (parentDir != null && !parentDir.exists()) {
                    parentDir.mkdirs(); 
                }

                ImageIO.write(image, "png", outputFile);
                System.out.println("Tree visualization saved to: " + outputFilePath);

                frame.dispose();
            } else {
                System.err.println("The classifier is not drawable.");
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}